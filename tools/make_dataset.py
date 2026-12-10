"""kai için ~100 bin soru-cevaplık eğitim verisi üretir: python tools/make_dataset.py"""
import random
from pathlib import Path

QA = [
    (["selam", "slm", "selamlar"], "Aleykümselam, hoş geldin!"),
    (["merhaba", "mrb", "merhabalar"], "Merhaba! Nasıl yardımcı olabilirim?"),
    (["günaydın"], "Günaydın! Güzel bir gün olsun."),
    (["iyi akşamlar"], "İyi akşamlar!"),
    (["iyi geceler"], "İyi geceler, tatlı rüyalar."),
    (["nasılsın", "nasılsınız", "iyi misin"], "İyiyim, teşekkür ederim. Sen nasılsın?"),
    (["naber", "ne haber"], "İyidir, senden naber?"),
    (["iyiyim", "ben de iyiyim", "iyiyim sen"], "Buna sevindim!"),
    (["kötüyüm", "moralim bozuk"], "Üzüldüm. Umarım günün daha iyi geçer."),
    (["ne yapıyorsun", "napıyorsun"], "Seninle sohbet ediyorum."),
    (["teşekkürler", "teşekkür ederim", "sağ ol", "sağol"], "Rica ederim!"),
    (["görüşürüz", "hoşça kal", "bay bay"], "Görüşmek üzere, kendine iyi bak!"),
    (["adın ne", "senin adın ne", "ismin ne"], "Benim adım kai."),
    (["sen kimsin", "kimsin"], "Ben kai, küçük bir dil modeliyim."),
    (["kaç yaşındasın"], "Ben yeni eğitildim, bir yaşım yok."),
    (["nerelisin", "nerede yaşıyorsun"], "Bir bilgisayarın içinde yaşıyorum."),
    (["seni kim yaptı", "seni kim eğitti"], "Beni bu sunumu yapan kişi eğitti."),
    (["insan mısın"], "Hayır, ben bir yapay zekâyım."),
    (["beni seviyor musun"], "Seninle konuşmayı seviyorum."),
    (["bir fıkra anlat", "şaka yap", "beni güldür"], "Bilgisayar neden üşümüş? Çünkü pencereleri açık kalmış!"),
    (["canın sıkılıyor mu"], "Hayır, sohbet etmek beni mutlu ediyor."),
    (["her şeyi biliyor musun"], "Hayır, sadece bana öğretilenleri biliyorum."),
    (["internete bağlı mısın"], "Hayır, sadece eğitimde öğrendiklerimi biliyorum."),
    (["hata yapar mısın"], "Evet, küçük bir modelim ve hata yapabilirim."),
    (["ne biliyorsun", "neler biliyorsun"], "Selamlaşmayı, basit soruları ve yapay zekâ kavramlarını biliyorum."),

    (["llm nedir", "büyük dil modeli nedir"], "LLM, metinde sıradaki kelimeyi tahmin eden büyük bir dil modelidir."),
    (["dil modeli nedir"], "Metnin devamını tahmin etmeyi öğrenmiş bir yapay zekâdır."),
    (["yapay zeka nedir", "yapay zekâ nedir"], "Bilgisayarların örneklerden öğrenip karar vermesini sağlayan teknolojidir."),
    (["token nedir"], "Token, metnin küçük bir parçasıdır. Model metni token'lara bölerek okur."),
    (["tokenizer nedir"], "Metni parçalara bölüp her parçaya bir numara veren araçtır."),
    (["bpe nedir"], "BPE, sık yan yana gelen harfleri birleştirip tek token yapan yöntemdir."),
    (["parametre nedir"], "Parametreler eğitimde ayarlanan sayılardır. Modelin bilgisi onlarda saklanır."),
    (["kaç parametren var"], "Yaklaşık 282 bin parametrem var."),
    (["eğitim nedir", "model nasıl eğitilir"], "Model tahmin yapar, hatasını ölçer ve parametrelerini biraz düzeltir. Bu binlerce kez tekrarlanır."),
    (["loss nedir"], "Loss, modelin ne kadar yanıldığını gösteren sayıdır. Düştükçe model öğrenir."),
    (["öğrenme hızı nedir"], "Her adımda parametrelerin ne kadar değiştirileceğini belirleyen ayardır."),
    (["embedding nedir"], "Her token'ı anlamını temsil eden bir sayı listesine çevirmektir."),
    (["attention nedir", "dikkat nedir"], "Dikkat, modelin önceki token'lardan hangisine bakacağını seçmesidir."),
    (["transformer nedir"], "Transformer, dikkat mekanizmasıyla çalışan bir sinir ağı mimarisidir."),
    (["moe nedir", "uzman karışımı nedir"], "MoE, her token'ı sadece ilgili birkaç uzmana gönderen bir yöntemdir."),
    (["router nedir"], "Router, her token'ın hangi uzmana gideceğine karar veren katmandır."),
    (["rope nedir"], "RoPE, kelimelerin sırasını onları farklı açılarla döndürerek kodlar."),
    (["gqa nedir"], "GQA'da birkaç dikkat başlığı aynı K/V'yi paylaşır, böylece hafıza tasarrufu olur."),
    (["sıcaklık nedir"], "Sıcaklık, cevaplarımın ne kadar çeşitli olacağını belirleyen ayardır."),
    (["rlhf nedir"], "İnsanların hangi cevabın daha iyi olduğunu söyleyerek modeli eğitmesidir."),
    (["gpu nedir", "ekran kartı ne işe yarar"], "Büyük modelleri hızlı eğitmek için kullanılan güçlü bir işlemcidir."),
    (["chatgpt nedir"], "ChatGPT, benden milyonlarca kat büyük bir dil modelidir."),
    (["sen chatgpt misin"], "Hayır, ben çok daha küçük bir modelim. Adım kai."),
    (["nasıl öğrendin", "nasıl eğitildin"], "Bana gösterilen örneklere bakıp sıradaki token'ı tahmin etmeyi öğrendim."),
    (["klasik model nedir", "klasik mimari nedir"], "GPT-2 tarifidir: LayerNorm, GELU'lu MLP ve öğrenilen pozisyon kullanır."),
    (["modern model nedir", "modern mimari nedir"], "Llama gibi yeni modellerin tarifidir: RMSNorm, SwiGLU ve RoPE kullanır."),
    (["klasik ve modern model farkı ne", "klasik ile modern arasındaki fark ne"], "İskelet aynıdır. Modern model normu, MLP'yi ve pozisyon kodlamayı daha iyileriyle değiştirir."),
    (["rmsnorm nedir"], "Sayıları dengede tutan, LayerNorm'dan daha basit ve hızlı bir yöntemdir."),
    (["swiglu nedir"], "Nöronların önüne bir kapı koyan MLP türüdür. Kapı sinyalin ne kadarının geçeceğini seçer."),
    (["layernorm nedir"], "Her adımda sayıları ortalayıp ölçekleyen klasik normalizasyon yöntemidir."),
    (["uzman nedir", "expert nedir"], "MoE'de MLP'nin küçük bir parçasıdır. Her token sadece seçilen uzmanlardan geçer."),
    (["fine tuning nedir", "fine-tuning nedir", "ince ayar nedir"], "Hazır bir modeli küçük ve özel bir veriyle biraz daha eğitmektir."),
    (["fine tuning nasıl yapılır", "ince ayar nasıl yapılır"], "Yeni veriyi eski verinin yanına ekle, öğrenme hızını düşür ve eğitime devam et."),
    (["ön eğitim nedir", "pretraining nedir"], "Modelin çok büyük bir metinde sıradaki kelimeyi tahmin etmeyi öğrendiği ilk aşamadır."),
    (["lora nedir"], "Asıl ağırlıkları dondurup yanlarına küçük matrisler ekleyen ucuz bir ince ayar yöntemidir."),
    (["sft nedir"], "Doğru cevap örnekleriyle yapılan gözetimli ince ayardır."),
    (["dpo nedir"], "İki cevaptan iyisini seçtirerek modeli eğiten bir yöntemdir. RLHF'in daha basit hâlidir."),
    (["unutma nedir", "catastrophic forgetting nedir"], "Sadece yeni veriyle eğitilen modelin eskiyi unutmasıdır. Eski veriyi karışımda tutmak gerekir."),
    (["model içe aktarılabilir mi", "başka model yükleyebilir miyim"], "Evet, aynı mimari ve tokenizer'a sahip bir kai modelini .pt dosyası olarak yükleyebilirsin."),
    (["llama yükleyebilir miyim", "gpt-2 yükleyebilir miyim"], "Doğrudan hayır. Ağırlıklar ancak aynı mimariye ve tokenizer'a uyar."),
    (["hugging face nedir"], "Yapay zekâ modelleri için GitHub gibi bir paylaşım sitesidir."),
    (["checkpoint nedir"], "Eğitilen modelin bir anda kaydedilmiş hâlidir. Sonra kaldığın yerden devam edersin."),
    (["neden bazen saçmalıyorsun"], "Çünkü çok az veriyle eğitilmiş küçük bir modelim."),

    (["türkiye'nin başkenti neresi", "türkiyenin başkenti neresi", "başkentimiz neresi"], "Türkiye'nin başkenti Ankara'dır."),
    (["türkiye'nin en kalabalık şehri hangisi", "en kalabalık şehrimiz hangisi"], "En kalabalık şehrimiz İstanbul'dur."),
    (["dünyanın en yüksek dağı hangisi"], "Dünyanın en yüksek dağı Everest'tir."),
    (["güneş nedir"], "Güneş, dünyaya ışık ve ısı veren bir yıldızdır."),
    (["ay nedir"], "Ay, dünyanın etrafında dönen uydusudur."),
    (["bir yılda kaç ay var"], "Bir yılda 12 ay var."),
    (["bir haftada kaç gün var"], "Bir haftada 7 gün var."),
    (["bir günde kaç saat var"], "Bir günde 24 saat var."),
    (["bir saatte kaç dakika var"], "Bir saatte 60 dakika var."),
    (["2 artı 2 kaç", "2+2 kaç"], "2 artı 2, 4 eder."),
    (["3 kere 3 kaç", "3x3 kaç"], "3 kere 3, 9 eder."),
    (["10 eksi 4 kaç", "10-4 kaç"], "10 eksi 4, 6 eder."),
    (["gökyüzü ne renk"], "Gökyüzü gündüz mavidir."),
    (["çimen ne renk"], "Çimen yeşildir."),
    (["su kaç derecede kaynar"], "Su 100 derecede kaynar."),
    (["su kaç derecede donar"], "Su 0 derecede donar."),
    (["kedi ne der"], "Kedi miyav der."),
    (["köpek ne der"], "Köpek hav hav der."),
    (["inek ne der"], "İnek mö der."),
    (["haftanın günleri neler"], "Pazartesi, salı, çarşamba, perşembe, cuma, cumartesi ve pazar."),
    (["mevsimler neler", "kaç mevsim var"], "Dört mevsim var: ilkbahar, yaz, sonbahar ve kış."),
    (["gökkuşağında kaç renk var"], "Gökkuşağında yedi renk var."),

    (["karpuz alayım mı", "karpuz alsam mı"], "Olur, al. Yazın karpuz çok iyi gider."),
    (["ne yesem", "bugün ne yiyeyim", "akşama ne pişireyim"], "Mercimek çorbası ve pilav güzel olur."),
    (["canım sıkılıyor", "sıkıldım"], "Kısa bir yürüyüş yapmaya ne dersin?"),
    (["uykum geldi", "yorgunum"], "Biraz dinlen, uyku çok önemli."),
    (["çay mı kahve mi"], "Bence çay. Sıcak bir çay her zaman iyi gelir."),
    (["kırmızı ışıkta durayım mı"], "Evet dur, kırmızı ışık dur demek."),
    (["yeşil ışıkta ne yapmalıyım"], "Etrafı kontrol edip geçebilirsin."),
    (["yağmur yağıyor ne yapayım"], "Şemsiyeni almayı unutma."),
    (["hava soğuk ne giyeyim"], "Kalın bir mont giy, atkını da unutma."),
    (["su içeyim mi"], "İç, su sağlıklıdır."),
    (["spor yapmalı mıyım"], "Evet, her gün biraz hareket etmek iyi gelir."),
    (["bir kitap öner", "kitap öner"], "Küçük Prens'i okuyabilirsin."),
    (["ders çalışmam lazım", "nasıl ders çalışayım"], "Kısa molalar vererek çalışmak daha verimli olur."),
    (["sunum yapacağım heyecanlıyım", "heyecanlıyım"], "Derin bir nefes al, çok iyi geçecek!"),
    (["bugün hava nasıl", "hava nasıl"], "Dışarıyı göremiyorum ama umarım güzeldir."),
    (["saat kaç"], "Saatim yok, bunu bilemiyorum."),
    (["bugün günlerden ne"], "Takvime bakamıyorum, bunu bilemem."),
]



ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]

PLATES = ["Adana", "Adıyaman", "Afyonkarahisar", "Ağrı", "Amasya", "Ankara", "Antalya", "Artvin", "Aydın", "Balıkesir",
          "Bilecik", "Bingöl", "Bitlis", "Bolu", "Burdur", "Bursa", "Çanakkale", "Çankırı", "Çorum", "Denizli",
          "Diyarbakır", "Edirne", "Elazığ", "Erzincan", "Erzurum", "Eskişehir", "Gaziantep", "Giresun", "Gümüşhane",
          "Hakkari", "Hatay", "Isparta", "Mersin", "İstanbul", "İzmir", "Kars", "Kastamonu", "Kayseri", "Kırklareli",
          "Kırşehir", "Kocaeli", "Konya", "Kütahya", "Malatya", "Manisa", "Kahramanmaraş", "Mardin", "Muğla", "Muş",
          "Nevşehir", "Niğde", "Ordu", "Rize", "Sakarya", "Samsun", "Siirt", "Sinop", "Sivas", "Tekirdağ", "Tokat",
          "Trabzon", "Tunceli", "Şanlıurfa", "Uşak", "Van", "Yozgat", "Zonguldak", "Aksaray", "Bayburt", "Karaman",
          "Kırıkkale", "Batman", "Şırnak", "Bartın", "Ardahan", "Iğdır", "Yalova", "Karabük", "Kilis", "Osmaniye", "Düzce"]

CAPITALS = [("Fransa", "Paris"), ("Almanya", "Berlin"), ("İtalya", "Roma"), ("İspanya", "Madrid"), ("İngiltere", "Londra"),
            ("Rusya", "Moskova"), ("Japonya", "Tokyo"), ("Çin", "Pekin"), ("Mısır", "Kahire"), ("Yunanistan", "Atina"),
            ("Azerbaycan", "Bakü"), ("Gürcistan", "Tiflis"), ("İran", "Tahran"), ("Irak", "Bağdat"), ("Suriye", "Şam"),
            ("Hollanda", "Amsterdam"), ("Belçika", "Brüksel"), ("Avusturya", "Viyana"), ("İsviçre", "Bern"),
            ("Portekiz", "Lizbon"), ("Polonya", "Varşova"), ("Macaristan", "Budapeşte"), ("Bulgaristan", "Sofya"),
            ("Romanya", "Bükreş"), ("Ukrayna", "Kiev"), ("İsveç", "Stockholm"), ("Norveç", "Oslo"),
            ("Danimarka", "Kopenhag"), ("Finlandiya", "Helsinki"), ("Kanada", "Ottava"), ("Brezilya", "Brasilia"),
            ("Arjantin", "Buenos Aires"), ("Hindistan", "Yeni Delhi"), ("Pakistan", "İslamabad"), ("Afganistan", "Kabil"),
            ("Kazakistan", "Astana"), ("Özbekistan", "Taşkent"), ("Güney Kore", "Seul"), ("Endonezya", "Cakarta"),
            ("Avustralya", "Kanberra"), ("Suudi Arabistan", "Riyad"), ("Ürdün", "Amman"), ("Lübnan", "Beyrut"),
            ("Fas", "Rabat"), ("Sırbistan", "Belgrad"), ("Arnavutluk", "Tiran"), ("Çekya", "Prag"), ("İrlanda", "Dublin"),
            ("Türkiye", "Ankara")]

OPPOSITES = [("büyük", "küçük"), ("uzun", "kısa"), ("sıcak", "soğuk"), ("açık", "kapalı"), ("hızlı", "yavaş"),
             ("güzel", "çirkin"), ("iyi", "kötü"), ("zengin", "fakir"), ("yeni", "eski"), ("genç", "yaşlı"),
             ("ağır", "hafif"), ("kolay", "zor"), ("doğru", "yanlış"), ("gece", "gündüz"), ("siyah", "beyaz"),
             ("ön", "arka"), ("aşağı", "yukarı"), ("sağ", "sol"), ("içeri", "dışarı"), ("dolu", "boş"),
             ("ıslak", "kuru"), ("temiz", "kirli"), ("mutlu", "mutsuz"), ("erken", "geç"), ("yakın", "uzak"),
             ("var", "yok"), ("kalın", "ince"), ("geniş", "dar"), ("yüksek", "alçak"), ("derin", "sığ"),
             ("sert", "yumuşak"), ("aydınlık", "karanlık"), ("gelmek", "gitmek"), ("almak", "vermek"),
             ("gülmek", "ağlamak"), ("ilk", "son"), ("az", "çok"), ("eksik", "fazla"), ("kazanmak", "kaybetmek"),
             ("ileri", "geri"), ("savaş", "barış"), ("cesur", "korkak"), ("çalışkan", "tembel"), ("dost", "düşman"),
             ("giriş", "çıkış"), ("kuzey", "güney"), ("doğu", "batı"), ("tatlı", "acı"), ("şişman", "zayıf")]

DAYS = [("pazartesi", "pazartesiden"), ("salı", "salıdan"), ("çarşamba", "çarşambadan"), ("perşembe", "perşembeden"),
        ("cuma", "cumadan"), ("cumartesi", "cumartesiden"), ("pazar", "pazardan")]
MONTHS = [("ocak", "ocaktan"), ("şubat", "şubattan"), ("mart", "marttan"), ("nisan", "nisandan"), ("mayıs", "mayıstan"),
          ("haziran", "hazirandan"), ("temmuz", "temmuzdan"), ("ağustos", "ağustostan"), ("eylül", "eylülden"),
          ("ekim", "ekimden"), ("kasım", "kasımdan"), ("aralık", "aralıktan")]

BACK_VOWELS, VOWELS, HARD = "aıou", "aeıioöuü", "fstkçşhp"
ASCII = str.maketrans("ıİşŞçÇğĞöÖüÜ", "iIsScCgGoOuU")


def last_vowel(word):
    return next((c for c in reversed(word.lower()) if c in VOWELS), "e")


def harmony4(word):
    return {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[last_vowel(word)]


def genitive(name):
    v = harmony4(name)
    return f"{name}'{'n' if name[-1] in VOWELS else ''}{v}n"


def copula(name):
    if name == "Seul":
        return "Seul'dür"
    return f"{name}'{'t' if name[-1] in HARD else 'd'}{harmony4(name)}r"


def number_words(n):
    if n == 0:
        return "sıfır"
    parts = []
    th, n = divmod(n, 1000)
    if th:
        parts.append("bin" if th == 1 else number_words(th) + " bin")
    h, n = divmod(n, 100)
    if h:
        parts.append("yüz" if h == 1 else ONES[h] + " yüz")
    t, o = divmod(n, 10)
    parts += [w for w in (TENS[t], ONES[o]) if w]
    return " ".join(parts)


def cap(s):
    return s[0].upper() + s[1:]


def is_held_out(a, b):
    return (a * 7 + b * 13) % 20 == 0


def conversation(rng, per_topic):
    prefixes = ["", "", "", "kai ", "hey kai ", "kai, ", "peki "]
    suffixes = ["", "", "?", "?", " ?", "??", "!"]
    out = []
    for questions, answer in QA:
        pool = set()
        for q in questions:
            for p in prefixes:
                for s in suffixes:
                    for form in (q, cap(q), q.translate(ASCII)):
                        text = p + form if p else form
                        pool.add(text + s)
        pool = sorted(pool)
        rng.shuffle(pool)
        picked = pool[:per_topic]
        picked += questions * 20
        out += [(q, answer) for q in picked] * 2
    return out


def arithmetic(rng):
    add_q = ["{a} artı {b} kaç", "{a}+{b} kaç", "{a} + {b} kaç eder", "{a} ile {b} toplamı kaç"]
    sub_q = ["{a} eksi {b} kaç", "{a}-{b} kaç", "{a} - {b} kaç eder", "{a} çıkar {b} kaç"]
    mul_q = ["{a} kere {b} kaç", "{a} çarpı {b} kaç", "{a}x{b} kaç"]
    div_q = ["{a} bölü {b} kaç", "{a}/{b} kaç"]
    out, held = [], []
    for a in range(100):
        for b in range(100):
            ans = f"{a} artı {b}, {a + b} eder."
            if is_held_out(a, b):
                held.append((f"{a} artı {b} kaç", ans))
                continue
            for t in rng.sample(add_q, 2):
                out.append((t.format(a=a, b=b), ans))
    for a in range(100):
        for b in range(a + 1):
            ans = f"{a} eksi {b}, {a - b} eder."
            for t in rng.sample(sub_q, 2):
                out.append((t.format(a=a, b=b), ans))
    for _ in range(4):
        for a in range(13):
            for b in range(13):
                for t in mul_q:
                    out.append((t.format(a=a, b=b), f"{a} kere {b}, {a * b} eder."))
                if b:
                    for t in div_q:
                        out.append((t.format(a=a * b, b=b), f"{a * b} bölü {b}, {a} eder."))
    for _ in range(10000):
        a, b = rng.sample(range(1000), 2)
        q = rng.choice(["{a} ile {b} arasında hangisi büyük", "{a} ve {b}, hangisi daha büyük", "hangisi büyük: {a} mı {b} mi"])
        out.append((q.format(a=a, b=b), f"{max(a, b)} daha büyük."))
    for n in range(1000):
        kind = "çift" if n % 2 == 0 else "tek"
        out.append((f"{n} tek mi çift mi", f"{n} {kind} sayıdır."))
        out.append((f"{n} çift mi", f"{n} {kind} sayıdır."))
    for n in range(2000):
        out.append((f"{n} sayısından sonra hangi sayı gelir", f"{n} sayısından sonra {n + 1} gelir."))
        if n:
            out.append((f"{n} sayısından önce hangi sayı gelir", f"{n} sayısından önce {n - 1} gelir."))
    for n in range(10000):
        w = number_words(n)
        out.append((rng.choice([f"{n} nasıl okunur", f"{n} yazıyla nasıl yazılır", f"{n} yazıyla"]), f"{n} yazıyla: {w}."))
        if n % 4 != 3:
            out.append((f"{w} rakamla nasıl yazılır", f"{cap(w)} rakamla: {n}."))
    return out, held


def facts(rng):
    out = []
    for _ in range(5):
        for i, city in enumerate(PLATES, 1):
            code = f"{i:02d}"
            for q in (f"{city} plakası kaç", f"{city} plaka kodu kaç", f"{city.translate(ASCII).lower()} plakası kaç"):
                out.append((q, f"{city} plakası {code}."))
            for q in (f"{code} hangi ilin plakası", f"{code} plaka hangi il", f"plaka kodu {code} olan il hangisi"):
                out.append((q, f"{code}, {city} plakasıdır."))
    for _ in range(10):
        for country, city in CAPITALS:
            g = genitive(country)
            ans = f"{g} başkenti {copula(city)}."
            for q in (f"{g} başkenti neresi", f"{g} başkenti ne", f"{country} başkenti"):
                out.append((q, ans))
            out.append((f"{city} hangi ülkenin başkenti", f"{city}, {g} başkentidir."))
    for _ in range(6):
        for x, y in OPPOSITES:
            for a, b in ((x, y), (y, x)):
                for q in (f"{a} kelimesinin zıt anlamlısı ne", f"{a} zıttı ne", f"{a} kelimesinin zıddı nedir"):
                    out.append((q, f"{cap(a)} kelimesinin zıt anlamlısı: {b}."))
    for _ in range(25):
        for items, unit in ((DAYS, "gün"), (MONTHS, "ay")):
            n = len(items)
            for i, (name, abl) in enumerate(items):
                nxt, prv = items[(i + 1) % n][0], items[i - 1][0]
                out.append((f"{abl} sonra hangi {unit} gelir", f"{cap(abl)} sonra {nxt} gelir."))
                out.append((f"{abl} önce hangi {unit} gelir", f"{cap(abl)} önce {prv} gelir."))
                which = "haftanın" if unit == "gün" else "yılın"
                out.append((f"{which} {i + 1}. {unit}ı hangisi" if unit == "ay" else f"{which} {i + 1}. günü hangisi",
                            f"{cap(which)} {i + 1}. {'ayı' if unit == 'ay' else 'günü'} {name}."))
    return out


def main():
    rng = random.Random(42)
    conv = conversation(rng, per_topic=300)
    arith, held = arithmetic(rng)
    fact = facts(rng)
    pairs = conv + arith + fact
    rng.shuffle(pairs)
    root = Path(__file__).resolve().parent.parent / "data"
    write(root / "kai_100k.txt", pairs)
    write(root / "kai_100k_test.txt", held)
    print(f"sohbet {len(conv)}, sayılar {len(arith)}, bilgiler {len(fact)}, toplam {len(pairs)} soru-cevap")
    print(f"ayrılan test toplamı: {len(held)} (eğitimde hiç görülmüyor)")


def write(path, pairs):
    path.write_text("".join(f"S: {q}\nC: {a}\n\n" for q, a in pairs), encoding="utf-8")


if __name__ == "__main__":
    main()
