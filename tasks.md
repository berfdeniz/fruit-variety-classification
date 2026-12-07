# Görevler — Kişi B

Bu dosya B'nin kalan işlerini, sırasını ve bitti sayılma koşullarını listeler. Genel plan: `docs/project_plan.md`.

## Mevcut durum

Tamamlananlar (A):
- Ortam, repo yapısı, 20 sınıfın indirilmesi
- EDA: `docs/eda_report.md`, `reports/figures/`
- Validation split: `splits/split.csv` ve `docs/dataset_decisions.md` (D5, D7). Planda B'nin işiydi; ekip kararıyla A tamamladı.

`splits/split.csv` sütunları: `path`, `cls`, `label`, `video`, `idx`, `angle`, `split`.

| split | görüntü | kullanım |
|---|---|---|
| `train` | 7.609 | eğitim |
| `val` | 1.599 | model seçimi, erken durdurma, hiperparametre |
| `unused` | 1.382 | **hiçbir yerde kullanılmaz** (tampon) |
| `test` | 3.552 | yalnızca en sondaki değerlendirme |

`label`, `configs/classes.yaml` içindeki sınıf sırasıdır (0–19).

## Kurulum

```bash
git clone https://github.com/berfdeniz/fruit-variety-classification.git
cd fruit-variety-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m fruitcls.download
pytest
```

## Çalışma kuralları

- `main`'e doğrudan push yok. Her iş için `feature/<isim>` dalı açılır ve PR ile birleştirilir.
- Kodda yorum ve docstring kullanılmaz; açıklamalar `docs/` ve `README.md` içine yazılır.
- Test verisi eğitimde, normalizasyon istatistiklerinde, hiperparametre ve model seçiminde kullanılmaz. Seçimler yalnızca val macro-F1 ile yapılır.
- `unused` görüntüler hiçbir aşamada yüklenmez.
- `data/raw/` altındaki dosyalar değiştirilmez. `splits/split.csv` iki kişinin onayı olmadan değiştirilmez.
- Her deney `docs/experiment_log.md` dosyasına yazılır. Kaydedilecek alanlar:
  - koşturan kişi, mimari ve pretrained ağırlıklar
  - optimizer, learning rate, batch size, epoch sayısı
  - loss, seed, durdurma kuralı
  - en iyi val macro-F1, eğitim süresi, cihaz
- Kişisel katkılar `docs/contributions.md` dosyasına yazılır.

## A'ya bağımlılıklar

| A'dan gelecek | B'nin hangi işi bekliyor | Durum |
|---|---|---|
| Ortak arayüz: Dataset ve model sözleşmesi, config alanları, çıktı formatı | B1'e başlamadan önce | hazır: `docs/interface.md` |
| `train.py`, `evaluate.py` | B4, B5 | hazır (sentetik veriyle test edildi) |
| Pretrained model fabrikası (EfficientNetB0) | B5 | hazır (`docs/pretrained_models.md`); koşular tamamlandı (PR C, `docs/experiment_log.md`) |
| E2 grayscale sonuçları | B6 (RGB/gri karşılaştırması) | B1–B3 bittikten sonra |

A'nın E2 ve E3 deneyleri B'nin transform'larını ve sıfırdan modellerini kullanır. Bu yüzden **B1–B3 önceliklidir.**

## Görevler

### B1 — Veri hattı
- [ ] `splits/split.csv` dosyasından `train`, `val` ve `test` bölümlerini yükleyen bir Dataset sınıfı; `unused` hiç yüklenmez.
- [ ] Görüntüler RGB olarak okunur ve `(tensor, label)` döner.
- [ ] Testler:
  - [ ] bölüm başına görüntü sayıları split ile aynı (7.609 / 1.599 / 3.552)
  - [ ] etiketler `configs/classes.yaml` sırasıyla uyumlu
  - [ ] `unused` görüntü yüklenmiyor

**Bitti:** testler geçiyor, PR açıldı.

### B2 — Transform'lar
Transform'lar config ile seçilebilir olmalı:

| Transform | Ayrıntı |
|---|---|
| Normalizasyon (sıfırdan modeller) | mean/std **yalnızca `train` bölümünden** hesaplanır; değerler dosyaya kaydedilir ve belgelenir |
| Normalizasyon (pretrained modeller) | her modelin torchvision ağırlıklarının beklediği giriş boyutu ve ImageNet mean/std |
| Grayscale | tek kanala çevrilip 3 kanala kopyalanır (bütün modellerde aynı) |
| Düşük çözünürlük | 64 ve 32 piksel: area (PIL `BOX`) ile küçültülür, bilinear ile model giriş boyutuna büyütülür |
| Color augmentation | `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)`, yalnızca train |
| Geometrik augmentation | hafif flip/rotate; parametreler A ile birlikte belirlenir, bütün deneylerde aynı kalır |

- [ ] Yukarıdaki transform'lar
- [ ] Val ve test transform'ları deterministik.
- [ ] Her transform için işlenmiş örnekleri gösteren bir figür: `reports/figures/11_transforms.png`.
- [ ] Testler:
  - [ ] çıktı boyutları ve kanal sayısı
  - [ ] grayscale çıktısında 3 kanal birbirine eşit
  - [ ] val/test transform'u aynı girdide aynı sonucu veriyor
  - [ ] normalizasyon istatistiklerinde test görüntüsü yok

**Bitti:** testler geçiyor, figür kontrol edildi, parametreler `docs/`'ta belgelendi.

### B3 — Sıfırdan modeller
- [ ] Baseline CNN: 4 conv bloğu (Conv–BN–ReLU–MaxPool), global average pooling, 20 sınıflı FC.
- [ ] Compact residual CNN: yaklaşık 4 residual blok, 1M'den az parametre.
- [ ] Testler:
  - [ ] sahte bir batch ile çıktı boyutu `(N, 20)`
  - [ ] forward ve backward geçişleri çalışıyor
  - [ ] parametre sayısı raporlanıyor

**Bitti:** testler geçiyor, mimari ve parametre sayıları belgelendi.

### B4 — E1, sıfırdan modeller (CE ve class-weighted CE dahil)
- [ ] Küçük bir alt kümeyle duman testi: loss düşüyor, boyutlar ve etiketler doğru.
- [ ] Baseline'da standart CE ile class-weighted CE karşılaştırması:
  - aynı model ve aynı ayarlar
  - ağırlıklar yalnızca `train` bölümündeki sınıf sayılarından hesaplanır
  - val macro-F1'i yüksek olan seçilir ve sonraki bütün deneylerde sabit tutulur
  - weighted sampler kullanılmaz, iki yöntem birleştirilmez
- [ ] Seçilen loss ile baseline ve residual CNN, her biri 3 seed.

**Bitti:**
- en iyi checkpoint'ler val macro-F1'e göre kaydedildi
- loss/metrik eğrileri üretildi
- `experiment_log.md` güncellendi
- loss kararı `docs/dataset_decisions.md` D3 bölümüne işlendi

### B5 — E4, color augmentation
- [ ] Modeller: baseline, residual ve EfficientNetB0. EfficientNetB0 A'nın fabrikasından gelir.
- [ ] Her model ColorJitter açık ve kapalı olarak eğitilir; bunun dışındaki her şey referans koşulla aynı.
- [ ] Değerlendirme iki testte yapılır:
  - temiz test
  - renk kaydırılmış test: sabit seed'li, deterministik bir renk kaydırması
- [ ] Değerlendirme test üzerinde yalnızca en sonda bir kez yapılır.

**Bitti:** sonuç tablosu (macro-F1, accuracy) ve kısa yorum `docs/` altında.

### B6 — Benzer türler arası hata analizi
- [ ] Aile bazında confusion matrix'ler: elma, armut, kiraz, limon, üzüm, şeftali/nektarin.
- [ ] EDA'daki zor çiftlerin incelenmesi (`docs/eda_report.md` §2):
  - Peach–Nectarine
  - Lemon–Lemon Meyer
  - Golden–Granny Smith
  - Golden–Pear Williams
  - Cherry 1–Plum
  - Grape Blue–Plum
- [ ] Yanlış sınıflandırılan örneklerden bir görüntü ızgarası.
- [ ] RGB ve grayscale modellerin hata farkları (A'nın E2 sonuçlarıyla).
- [ ] Kontrollü arka planın genellemeyi nasıl sınırladığına dair kısa bir tartışma.

**Bitti:** şekiller `reports/figures/` altında, metin rapora hazır.

### B7 — Rapor ve sunum (A ile ortak)
- [ ] B'nin bölümleri: veri hattı ve transform'lar, sıfırdan modeller, E4, hata analizi.
- [ ] Sunumda kendi kısımları.
