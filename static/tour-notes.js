// Sunumda her adımın altında çıkan gündelik hayat örnekleri, somut sayılar ve olası sorular.
// Anahtar, tour.js'teki adım başlığıdır.
const TOUR_NOTES = {
  "Dil modeli nedir?": {
    life: `<p><b>Telefon klavyesi:</b> "Yarın görüşü…" yazınca klavye "rüz" önerir. Dil modeli bu öneri çubuğunun milyarlarca kat güçlü hâli. Klavye son 2–3 kelimeye bakar, model ise sayfalarca metne bakar.</p>
      <p><b>Polisiye roman:</b> Bir romanın son cümlesi "Katil …" diye bitiyor. Boşluğu doğru doldurmak için bütün kitabı anlamış olmak gerekir. "Sıradaki kelimeyi tahmin et" basit bir görev gibi görünür ama iyi yapmak için dilbilgisini, bilgiyi ve mantığı öğrenmek zorundasın. Model de bunları bu yüzden öğrenir.</p>`,
    qa: [
      ["Model düşünüyor mu, anlıyor mu?", "Bu tartışmalı. Kesin olan: model içeride kelimeler arasındaki ilişkileri sayılarla temsil ediyor ve bu temsil sayesinde yeni sorulara cevap verebiliyor. İnsan gibi bir bilinci olduğuna dair bir kanıt yok."],
      ["İnternete bakıp mı cevap veriyor?", "Hayır. Eğitimde okuduğu metinlerden öğrendiği kalıplar ağırlıklarda saklanıyor. Cevap verirken bir yere bakmıyor; internete bağlanan sistemler bunu ayrıca bir araçla yapıyor."],
    ],
  },
  "Yol haritası": {
    life: `<p><b>Aşçılık:</b> Malzeme (<b>veri</b>) alınır, doğranır (<b>tokenizer</b>), bir tarifle (<b>model mimarisi</b>) defalarca denenip tadı düzeltilir (<b>eğitim</b>) ve sonunda servis edilir (<b>kullanım</b>). Kötü malzemeyle iyi yemek olmaz; kötü veriyle de iyi model olmaz.</p>`,
  },
  "Veri: modelin tek öğretmeni": {
    life: `<p><b>Çocuk ve şive:</b> Sivas'ta büyüyen çocuk Sivas şivesiyle, İzmir'de büyüyen İzmir şivesiyle konuşur. Kimse ona kural anlatmadı, duyduklarından çıkardı. Model de hangi metni okuduysa onun gibi konuşur.</p>
      <p><b>Sadece maç yorumu dinleyen biri</b> her şeye "topu filelere gönderdi" der. Model de tek tip veriyle eğitilirse her soruya o tarzda cevap verir. Verinin çeşitliliği bu yüzden önemli.</p>`,
    numbers: `<p>Bizim Türkçe modelde 1 milyar token kullandık. Bu kabaca <b>6–7 bin kitap</b> eder (bir kitap ≈ 100 bin kelime ≈ 160 bin token varsayımıyla). Büyük modeller ise 15 trilyon token civarı okuyor; bu da kabaca <b>100 milyon kitap</b>. Kaba tahminler, ama ölçek farkını gösteriyor.</p>`,
    qa: [
      ["Veri nereden geliyor?", "Büyük modellerde çoğunlukla internetten toplanan ve temizlenen sayfalar, kitaplar, kod ve Vikipedi. Bizim Türkçe model FineWeb-2 adlı açık bir web veri setinin Türkçe kısmıyla eğitildi."],
      ["Yanlış bilgi okursa ne olur?", "Onu da öğrenir. Model doğruyu yanlıştan kendiliğinden ayıramaz; bu yüzden verinin temizlenmesi ve sonradan düzeltici ince ayar yapılması gerekiyor."],
    ],
  },
  "Örnekler ve durma işareti": {
    life: `<p><b>Telsizdeki "tamam":</b> Telsizle konuşanlar cümle sonunda "tamam" der; karşı taraf "sıra bende" diye anlar. ⏹ işareti modelin "tamam"ıdır. Bunu öğrenmemiş bir model, telsizi bırakmayan biri gibi durmadan konuşur.</p>
      <p><b>Mektup kalıbı:</b> "Sayın …" ile başlayıp "Saygılarımla" ile biten mektuplar okuya okuya bu kalıbı öğrenirsin. Model de → ve ⏹ arasındaki kalıbı aynı yolla öğrenir.</p>`,
  },
  "Tokenizer: metni sayıya çevirmek": {
    life: `<p><b>Posta kodu:</b> Postacı "Kızılay Mahallesi" yerine 06420'ye bakar, iş hızlanır. Tokenizer da her parçaya bir numara verir; model sadece numaraları görür.</p>
      <p><b>Mors alfabesi:</b> Harfler kısa-uzun sinyallere çevrilir, karşı tarafta geri çevrilir. Tokenizer da metni sayıya, model çıktısını tekrar metne çevirir.</p>`,
    qa: [["Model 'kedi' kelimesinin ne olduğunu biliyor mu?", "Başta hayır; kedi sadece bir numara. Eğitimle o numaranın 'köpek' ve 'miyav' ile ilişkili olduğunu öğrenir. Anlam, numaraların birbirine göre konumunda oluşur."]],
  },
  "Token'lar": {
    life: `<p><b>LEGO:</b> Her token bir LEGO parçası. Aynı renk ve şekildeki parçalar aynı numarayı taşır. Model yeni cümleleri hazır parçaları farklı sırayla dizerek kurar.</p>`,
  },
  "BPE: akıllı parçalama": {
    life: `<p><b>Türkçe ekler:</b> "ev-ler-imiz-den" kelimesini düşün. Her kelimeyi ayrı ayrı ezberlemek yerine kök ve ekleri ayrı parça olarak tutmak çok daha verimli. BPE, metinde sık geçen parçaları (ler, imiz, den…) kendiliğinden bulur.</p>
      <p><b>Kısaltmalar:</b> Sık kullandığımız şeyleri kısaltırız (TBMM, vb., Dr.). BPE de sık geçen harf dizilerine tek bir kısa kod verir.</p>`,
    numbers: `<p>Kendi Türkçe tokenizer'ımız bir kelimeyi ortalama <b>1,62 token</b> ile yazıyor. Çok dilli Qwen tokenizer'ı aynı Türkçe metin için kelime başına <b>2,58 token</b> harcıyor. Yani Türkçe'ye özel tokenizer aynı metni <b>%37 daha az</b> token'la ifade ediyor: model aynı hafızaya daha çok metin sığdırıyor, eğitim de daha ucuz oluyor.</p>`,
    qa: [["Neden kelime kelime bölmüyoruz?", "Türkçede bir kökten yüzlerce kelime türeyebilir; hepsini sözlüğe koymak imkânsız. Harf harf bölmek de çok uzun diziler yapar. BPE ikisinin ortası."]],
  },
  "Modelin tek görevi": {
    life: `<p><b>Kelime tamamlama oyunu:</b> "Ayağını yorganına göre…" desem herkes "uzat" der. Model eğitim boyunca milyarlarca kez bu oyunu oynuyor ve her yanlışta biraz düzeltiliyor.</p>
      <p>Tek bir cümle bile çok sayıda alıştırma demek: "Bugün / hava / çok / güzel" cümlesinden "Bugün → hava", "Bugün hava → çok", "Bugün hava çok → güzel" diye üç ayrı tahmin sorusu çıkar.</p>`,
  },
  "Modelin beyni: Transformer": {
    life: `<p><b>Şirketteki departmanlar:</b> Bir dilekçe önce danışmaya gelir, sonra sırayla birimlerden geçer ve her birim üstüne not ekler. Transformer'daki <b>katmanlar</b> bu birimler gibi. İlk katmanlar harf ve ek gibi basit şeylere, sonrakiler cümle anlamına, en üsttekiler "sırada ne gelmeli" sorusuna odaklanır.</p>
      <p><b>Bağlam = masa büyüklüğü:</b> Küçük masaya iki sayfa sığar, büyük masaya bütün dosya. Bağlam ne kadar büyükse model o kadar uzun metni aynı anda görür.</p>`,
    numbers: `<p>Bizim 25M Türkçe model: <b>8 katman</b>, bağlam <b>512 token</b> (yaklaşık 300 kelime, bir sayfa). Bugünkü büyük modellerin bağlamı 128 bin token ve üstü; bu da bir romanın tamamı demek.</p>`,
  },
  "Parametre nedir?": {
    life: `<p><b>Ses mikseri:</b> Bir stüdyodaki ses masasında yüzlerce düğme var; ses mühendisi şarkı güzel duyulana kadar hepsini azar azar ayarlar. Model milyonlarca düğmeli bir mikser. Eğitim, bu düğmeleri tahminler doğru çıkana kadar otomatik olarak çeviren mühendis.</p>
      <p>Kimse tek tek düğmelere "bu düğme başkenti biliyor" diye anlam vermez. Bilgi, düğmelerin <b>birlikte</b> oluşturduğu desende saklıdır.</p>`,
    numbers: `<p>Her parametre 4 baytlık bir sayı. <b>25 milyon</b> parametre ≈ <b>100 MB</b> dosya (bir film fragmanı kadar). 50 milyon ≈ 200 MB. 70 milyarlık bir model ise 140 GB'ı (yarım duyarlıkla) bulur; tek bir ev bilgisayarına sığmaz.</p>`,
    qa: [["Parametre arttıkça model hep iyileşir mi?", "Yeterli veri varsa evet. Kabaca kural: her parametre için ~20 token veri gerekir. 25M model ≈ 500M token, 50M model ≈ 1B token ister. Veri az kalırsa büyük model ezberlemeye başlar."]],
  },
  "Eğitim nasıl çalışır?": {
    life: `<p><b>Dart atmak:</b> Atarsın, hedefin solunda kalır, bir dahakine biraz sağa nişan alırsın. Eğitim de böyle: tahmin, hatayı ölç, düğmeleri hatanın tersine biraz çevir, tekrarla.</p>
      <p><b>Öğrenme hızı = duş musluğu:</b> Su soğuksa musluğu birden sonuna kadar çevirirsen haşlanırsın, sonra tekrar donarsın (model "savrulur"). Milim milim çevirirsen de ılık suya ulaşman yarım saat sürer. Doğru ayar ikisinin arasında.</p>
      <p><b>Batch = anket:</b> Tek bir kişiye sorup karar verirsen yanılırsın; 100 kişiye sorarsan daha güvenilir bir yön bulursun. Batch, bir adımda kaç örneğin ortalamasına bakıldığı.</p>`,
    numbers: `<p>Bizim 50M Türkçe model 15.115 adımda toplam 991 milyon token görüyor. Her adımda yaklaşık 65 bin token'a bakıp düğmeleri bir kez çeviriyor.</p>`,
  },
  "Loss: hata puanı": {
    life: `<p><b>Golf skoru:</b> Golfte düşük skor iyidir. Loss da öyle: ne kadar düşükse model o kadar az yanılıyor.</p>
      <p><b>Kaç şık arasında kararsız?</b> Loss'u daha anlaşılır yapmanın yolu "perplexity". Kabaca şu demek: model her kelimede kaç seçenek arasında kararsız kalıyor? Çoktan seçmeli bir sınavda 51 şık arasında tahmin yapmakla 32 şık arasında tahmin yapmak arasındaki fark gibi.</p>`,
    numbers: `<p>Bizim Türkçe modeller:</p>
      <ul><li><b>25M:</b> loss 3,94 → model her kelimede <b>~51</b> seçenek arasında kararsız.</li>
      <li><b>50M (hedef):</b> loss ~3,5 → <b>~32</b> seçenek.</li>
      <li>Rastgele tahmin eden model (32 bin kelimelik sözlük): loss ~10,4 → 32 bin seçenek.</li></ul>
      <p>Yani 25M model, rastgele tahmine göre seçenekleri 600 kat daraltmış durumda.</p>`,
    qa: [["Loss sıfır olabilir mi?", "Hayır; dilde gerçek belirsizlik var. 'Bugün kahvaltıda … yedim' cümlesinin tek doğru cevabı yok. En iyi modeller bile 1,5–2 civarında kalır."]],
  },
  "Öğrenmeyi canlı izle": {
    life: `<p><b>Bebeğin konuşmaya başlaması:</b> Önce anlamsız sesler ("agu"), sonra hece ("ba-ba"), sonra kelime, en sonunda cümle. Ekranda modelin cevabı da aynı sırayı izliyor: rastgele harfler → hecemsi parçalar → kelimeler → doğru cevap.</p>`,
  },
  "Modelin içine bakalım": {
    life: `<p><b>Beyin taraması (MR):</b> Doktorlar bir kişiye resim gösterip beynin hangi bölgesinin yandığına bakar. Burada da modele bir kelime yazıp hangi nöronların yandığını izliyoruz. Farkımız şu: modelin içini tamamen görebiliyoruz ve istediğimiz kadar tekrar edebiliyoruz.</p>`,
  },
  "Bağlam": {
    life: `<p><b>Kısa süreli hafıza:</b> Telefonda biri sana numara söylerken aklında tutarsın, ama yarım saat sonra unutursun. Bağlam modelin kısa süreli hafızası. Pencereye sığmayan eski mesajları <b>hiç görmez</b>; sohbet uzayınca baştakini "unutmasının" sebebi bu.</p>`,
  },
  "Embedding": {
    life: `<p><b>Haritadaki koordinatlar:</b> Her şehrin bir enlemi ve boylamı var; Ankara ile Kırıkkale'nin koordinatları birbirine yakın. Embedding her kelimeye böyle bir koordinat verir, ama 2 değil yüzlerce boyutta. Anlamca yakın kelimeler haritada yakın durur.</p>
      <p>Ünlü örnek: <b>kral − erkek + kadın ≈ kraliçe</b>. Haritada "erkek"ten "kadın"a giden yön, "kral"dan "kraliçe"ye giden yönle hemen hemen aynı çıkıyor. Kimse bunu öğretmedi; model metinden çıkardı.</p>`,
    numbers: `<p>Bizim 25M modelde her token <b>384 sayılık</b> bir koordinatla temsil ediliyor.</p>`,
  },
  "Katmanlar ve MLP": {
    life: `<p><b>Toplantı ve masa başı:</b> Bir ekip önce toplantı yapıp herkes birbirinden bilgi alır (<b>dikkat</b>), sonra herkes masasına dönüp aldığı bilgiyi kendi başına işler (<b>MLP</b>). Her katmanda bu iki adım tekrarlanıyor.</p>
      <p><b>Dedektör nöronlar:</b> Araştırmacılar büyük modellerde "tırnak içindeyiz", "bu bir şehir adı", "bu Python kodu" gibi durumlarda yanan nöronlar buldu. Burada da bazı nöronların belirli harflerde yandığını görebilirsin.</p>`,
  },
  "Dikkat haritası": {
    life: `<p><b>"Ali topu Ayşe'ye attı, o da yakaladı."</b> "O" kim? Bunu anlamak için cümlenin başına geri bakarsın. Dikkat mekanizması tam olarak bu: her kelime, anlamını netleştirmek için önceki hangi kelimelere bakması gerektiğine karar verir.</p>
      <p><b>Göz takibi ısı haritası:</b> Reklamcılar insanların bir web sayfasında nereye baktığını ölçüp ısı haritası çıkarır. Dikkat haritası da modelin "nereye baktığının" ısı haritası.</p>`,
  },
  "Çıktı: bir olasılık dağılımı": {
    life: `<p><b>Hava durumu:</b> Meteoroloji "yarın kesin yağmur yağacak" demez, "%70 yağmur" der. Model de "sıradaki kelime kesin bu" demez, her kelimeye bir yüzde verir.</p>
      <p>"Türkiye'nin başkenti …" sorusunda iyi bir model "Ankara"ya %95 verir. "Bugün kendimi …" cümlesinde ise "iyi", "yorgun", "mutlu" gibi birçok kelimeye yakın yüzdeler verir, çünkü birden fazla doğru var.</p>`,
  },
  "Cevap üretmek": {
    life: `<p><b>Domino:</b> Her taş bir öncekine bağlı dizilir. Model de her token'ı önceki token'lara bakarak seçer ve sonra onu da girdiye ekler. Cevabın başında yanlış bir taş koyarsa, sonraki taşlar o yanlışın üstüne dizilir; modelin bazen kendinden emin şekilde saçmalamasının bir sebebi bu.</p>`,
  },
  "Sıcaklık: yaratıcılık ayarı": {
    life: `<p><b>Restoranda sipariş:</b> Sıcaklık 0: her seferinde en sevdiğin yemeği söylersin, hiç sürpriz yok. Orta sıcaklık: çoğunlukla sevdiklerinden birini, bazen yeni bir şeyi denersin. Çok yüksek sıcaklık: menüden gözü kapalı seçersin; bazen keşif, çoğu zaman pişmanlık.</p>`,
    numbers: `<p>Kullanım önerisi: bilgi sorusu ve kod için <b>0–0,3</b>; sohbet için <b>0,7</b>; şiir, slogan, fikir üretmek için <b>0,9–1,1</b>.</p>`,
  },
  "Konuşarak öğretmek": {
    life: `<p><b>İşe yeni başlayan çalışan:</b> Usta "şunu böyle değil, böyle yap" der; çalışan düzeltir. Bir de "iki rapordan bu daha iyi olmuş" der; çalışan neyin beğenildiğini anlar. Birincisi <b>SFT</b> (doğru cevabı göstermek), ikincisi <b>RLHF/DPO</b> (iki cevaptan iyisini seçmek).</p>
      <p><b>Gerçek bir tuzak:</b> kai'ye "en iyi içecek → kahve" öğrettiğimizde, daha önce bildiği "en iyi yiyecek → elma" cevabı da kahveye kaydı. Çünkü iki soru birbirine çok benziyor ve aynı düğmeleri paylaşıyor. Bunu "korunan sorular" ve eski örnekleri tekrar etme ile çözdük. Büyük modellerde de aynı sorun var.</p>`,
  },
  "Klasik model nedir?": {
    life: `<p><b>Otomobil şasisi:</b> 1990'ların bir arabasıyla bugününkü aynı temel düzende: dört tekerlek, motor, direksiyon. Değişen parçalar; enjeksiyon, ABS, daha verimli motor. Klasik ve modern dil modelleri de aynı iskelete sahip, sadece bazı parçalar yenilendi.</p>`,
  },
  "Klasik ve modern": {
    life: `<ul><li><b>RMSNorm = ses dengeleyici:</b> Televizyonda reklama geçince ses birden yükselmesin diye otomatik ses seviyesi ayarı vardır. Normalizasyon, katmanlardan geçen sayıların "sesini" sabit tutar.</li>
      <li><b>SwiGLU = vana:</b> Su borusundaki vana suyun ne kadarının geçeceğini ayarlar. SwiGLU her nöronun önüne öğrenilen bir vana koyar.</li>
      <li><b>RoPE = saat kolları:</b> Saat 3 ile saat 5 arasındaki açı, saat 9 ile saat 11 arasındaki açıyla aynıdır. RoPE her kelimeyi sırasına göre döndürür; böylece model "kaçıncı kelime" değil "aradaki mesafe ne" sorusuna bakar.</li></ul>`,
  },
  "GQA: ortak not defteri": {
    life: `<p><b>Ortak ansiklopedi:</b> Altı öğrenci aynı ödevi yapıyor. Her birine ayrı bir ansiklopedi takımı almak yerine, üç kişiye bir takım verirsin. Herkes kendi sorusunu soruyor ama aynı kaynaktan okuyor. Raf yeri azalıyor, ödev kalitesi neredeyse aynı kalıyor.</p>`,
    numbers: `<p>Bizim 25M Türkçe modelde <b>6 dikkat gözü</b> var ama sadece <b>2 not defteri</b> (her defteri 3 göz paylaşıyor). Uzun sohbetlerde hafıza ihtiyacı 3'te 1'e iniyor. Llama 3 70B'de 64 göz 8 defter paylaşıyor.</p>`,
  },
  "MoE: uzmanlar komitesi": {
    life: `<p><b>Hastane:</b> Hasta danışmaya gelir, danışma şikâyete bakıp onu kardiyolojiye ya da ortopediye yönlendirir. Hastanede 50 doktor var ama her hastayı sadece 1–2'si görür. Hastane büyüdükçe kapasite artar, her hastanın beklediği süre ise uzamaz.</p>
      <p><b>Bir fark:</b> Gerçek modellerdeki uzmanlar "tıp uzmanı", "tarih uzmanı" gibi konulara ayrılmıyor. Daha çok token türüne göre uzmanlaşıyorlar: biri noktalama işaretlerine, biri sayılara, biri fiil eklerine bakıyor. Hastane örneğindeki danışma da aslında "hangi konu" değil "hangi tür vaka" diye bakan bir danışma.</p>`,
    numbers: `<ul><li><b>DeepSeek-V3:</b> toplam 671 milyar parametre, her token'da sadece <b>~37 milyarı</b> çalışıyor (%5,5).</li>
      <li><b>Mixtral 8x7B:</b> 8 uzman, her token'da 2'si seçiliyor; toplam ~47 milyar, çalışan ~13 milyar.</li></ul>
      <p>Yani DeepSeek-V3, 671 milyarlık bir modelin bilgisine sahip ama 37 milyarlık bir model hızında cevap veriyor. Dezavantajı: bütün uzmanlar yine de hafızada durmak zorunda.</p>`,
    qa: [["Router yanlış uzmana gönderirse?", "Router da eğitimle öğreniyor; yanlış yönlendirme loss'u artırdığı için zamanla düzeltiliyor. Ayrıca her token'ı birden fazla uzmana göndermek tek uzmanın hatasını yumuşatıyor."]],
  },
  "Uzmanları görmek": {
    life: `<p><b>Hastanenin günlük raporu:</b> Hangi hasta hangi bölüme gitti, tablo hâlinde. Buradaki renkli panel de her harfin hangi uzmana gittiğinin raporu. Birkaç denemede aynı tür harflerin hep aynı uzmana gittiğini görebilirsin.</p>`,
  },
  "Modeli saklamak": {
    life: `<p><b>Oyun kaydı:</b> Bilgisayar oyununda kayıt alırsın; elektrik gidince baştan başlamazsın. Eğitim de düzenli olarak "checkpoint" alır. Mac'te 50M model eğitirken bilgisayar kapansa bile son kayıttan devam ediyor.</p>`,
    numbers: `<p>25M modelin sadece ağırlıkları ~<b>100 MB</b>. Eğitime devam edebilmek için kaydedilen dosya ise ~<b>300 MB</b>, çünkü optimizer her düğme için iki not daha tutar ("bu düğme son zamanlarda hangi yöne ve ne kadar hızlı dönüyordu"). Sadece kullanmak için 100 MB'lık dosya yeterli.</p>`,
  },
  "Ön eğitim ve ince ayar": {
    life: `<p><b>Tıp fakültesi ve uzmanlık:</b> Altı yıl tıp fakültesi okursun (<b>ön eğitim</b>): genel bilgi, yıllar sürer. Sonra kardiyolojide uzmanlık yaparsın (<b>ince ayar</b>): daha kısa, daha odaklı. Uzmanlıkta tıbbı baştan öğrenmezsin, üstüne eklersin.</p>
      <p><b>Bizden gerçek örnek:</b> Ön eğitimi biten Türkçe model "Türkiye'nin başkenti" sorusuna "İstanbul" diyordu: web metinlerinde İstanbul çok daha sık geçtiği için en olası devam oydu. Soru-cevap örnekleriyle ince ayar (SFT) sonrası "Ankara" demeye başladı.</p>`,
    numbers: `<p>Bizim 25M Türkçe model: ön eğitim Mac M4'te <b>~17 saat</b> (saniyede ~8 bin token). İnce ayar (SFT) ise bunun küçük bir kısmı sürüyor.</p>`,
  },
  "kai'de fine-tuning nasıl yapılır?": {
    life: `<p><b>Unutma tuzağı:</b> Lisede Almanca öğrenip yıllarca hiç kullanmazsan unutursun. Model de sadece yeni veriyle eğitilirse eskiyi unutur. Çözüm, yeni dili öğrenirken eskisini de arada bir konuşmak: eski veriyi karışımda tutmak.</p>`,
  },
  "LoRA: modelin üstüne yama": {
    life: `<p><b>Kitaba yapışkan not:</b> Kitabı baştan yazmak yerine kenarlarına post-it yapıştırırsın. Kitap aynı kalır, notları istediğin zaman söküp başka not takabilirsin. LoRA modelin üstüne bu post-it'leri ekliyor.</p>
      <p><b>Telefon kamerasına takılan lens:</b> Telefonu değiştirmeden geniş açı lensi takıp çıkarabilirsin. Aynı modele bir "hukuk yaması", bir "Sivas yaması" takılabilir.</p>`,
    numbers: `<p>LoRA stüdyosunda 25M modele Sivas bilgisini öğrettiğimiz yama sadece <b>birkaç MB</b>; modelin kendisi 100 MB. 65 milyarlık bir modelde tam ince ayar için yüzlerce GB ekran kartı hafızası gerekirken, QLoRA ile 48 GB'lık tek bir karta sığıyor.</p>`,
    qa: [["Yama modelin bilgisini değiştiriyor mu?", "Asıl ağırlıklar hiç değişmiyor. Yama, çıktıya küçük bir düzeltme ekliyor. İstersen 'birleştir' ile yamayı kalıcı olarak modele de gömebilirsin; kai'deki birleştir düğmesi bunu yapıyor."]],
  },
  "Model içe aktarmak": {
    life: `<p><b>Priz adaptörü:</b> Avrupa fişini Türkiye prizine takamazsın ama arada adaptör varsa olur. Bizim Türkçe model kendi biçiminde eğitildi; bunu Llama biçimine çeviren bir adaptör yazdık. Böylece Hugging Face araçlarıyla (LoRA stüdyosu, Ollama gibi) çalışabiliyor. Çevirme hatasız: iki biçimdeki çıktılar milyonda birkaç fark ediyor.</p>`,
  },
  "Gerçek bir Türkçe model": {
    life: `<p><b>Ev yapımı ekmek ile fabrika ekmeği:</b> Tarif aynı: un, su, maya, fırın. Fabrika günde 100 bin ekmek çıkarıyor, sen evde bir tane. Bizim Türkçe model de büyük modellerle aynı tarifle yapıldı; fark fırının büyüklüğünde.</p>`,
    qa: [
      ["Neden ChatGPT kadar iyi değil?", "ChatGPT sınıfı modeller bizim modelden binlerce kat büyük, binlerce kat fazla veri görmüş ve aylarca binlerce GPU'da eğitilmiş. Yöntem aynı; ölçek farklı."],
      ["Bunu şirkette kullanabilir miyiz?", "Bu boyuttaki bir model sohbet asistanı olmak için küçük. Ama dar ve tekrarlayan bir iş için (belirli bir formatta sınıflandırma, kısa metin üretme) ince ayarla işe yarar hâle gelebilir. Şirket verisi kullanılacaksa model ve veri şirket içinde kalmalı."],
    ],
  },
  "Ölçek: ne kadar büyütmeli?": {
    life: `<p><b>Kütüphane ve okuyucu:</b> Büyük bir beyne az kitap verirsen ezberler; küçük bir beyne çok kitap verirsen hepsini sığdıramaz. İkisinin dengesi var: araştırmacılar her parametre için yaklaşık <b>20 token</b> veri gerektiğini buldu (Chinchilla kuralı).</p>`,
  },
  "Öğretmen model: usta-çırak": {
    life: `<p><b>Usta-çırak:</b> Çırak ustanın yaptığını izleyerek ve ustanın verdiği alıştırmaları çözerek öğrenir; usta da çırağın işini kontrol eder. Büyük bir model (usta) küçük modelimize (çırak) soru-cevap üretiyor, sonra çırağın cevaplarını notluyor. Buna <b>distillation</b> (damıtma) deniyor; birçok küçük açık model bu yolla eğitiliyor.</p>`,
  },
  "Sohbet terminali": {
    life: `<p><b>Kör tadım:</b> Aynı soruyu iki modele aynı anda sorup cevapları yan yana görmek, iki çayı aynı anda tatmak gibi. Hangisinin daha iyi olduğunu anlatmaktan çok, göstermek ikna eder.</p>`,
  },
  "Özetle bir LLM": {
    life: `<p><b>Tek cümlelik özet:</b> Çok büyük miktarda metin okuyup "sırada ne gelir" oyununu oynayan, bu oyunda ustalaştıkça dili, bilgiyi ve biraz da mantığı öğrenen milyonlarca düğmeli bir makine. Sonra insanlar ona "nasıl iyi bir yardımcı olunur" diye ayrıca ders veriyor.</p>`,
    qa: [
      ["Model neden bazen uyduruyor (halüsinasyon)?", "Çünkü görevi doğruyu söylemek değil, 'en olası devamı' üretmek. Bilmediği bir konuda da akıcı ve olası görünen bir cevap üretir. Bu yüzden önemli bilgiler kaynağından kontrol edilmeli."],
      ["Yazdıklarımızı öğreniyor mu?", "Sohbet sırasında hayır; ağırlıklar değişmiyor. Sadece o sohbetin bağlamında hatırlıyor. Şirketler kullanıcı verisiyle sonradan eğitim yapabilir; bu yüzden gizli bilgiyi dış hizmetlere yazmamak gerekiyor."],
    ],
  },
};
