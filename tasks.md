# Görevler — Kişi B

Bu dosya B'nin kalan işlerini, sırasını ve bitti sayılma koşullarını listeler. Genel plan: `docs/project_plan.md`.

**Durum (2026-12-08):** B1–B6 tamamlandı ve `main`'e birleştirildi (PR #4–#10). B6 güncel koşularla yeniden üretildi (`docs/error_analysis.md`). B7 (rapor ve sunum) açık.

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
| E2 grayscale sonuçları | B6 (RGB/gri karşılaştırması) | hazır (`docs/experiment_log.md`, E2); B6'ya eklendi (`docs/error_analysis.md`) |

A'nın E2 ve E3 deneyleri B'nin transform'larını ve sıfırdan modellerini kullanır. Bu yüzden **B1–B3 önceliklidir.**

## Görevler

### B1 — Veri hattı
- [x] `splits/split.csv` dosyasından `train`, `val` ve `test` bölümlerini yükleyen bir Dataset sınıfı; `unused` hiç yüklenmez.
- [x] Görüntüler RGB olarak okunur ve `(tensor, label)` döner.
- [x] Testler:
  - [x] bölüm başına görüntü sayıları split ile aynı (7.609 / 1.599 / 3.552)
  - [x] etiketler `configs/classes.yaml` sırasıyla uyumlu
  - [x] `unused` görüntü yüklenmiyor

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

- [x] Yukarıdaki transform'lar
- [x] Val ve test transform'ları deterministik.
- [x] Her transform için işlenmiş örnekleri gösteren bir figür: `reports/figures/11_transforms.png`.
- [x] Testler:
  - [x] çıktı boyutları ve kanal sayısı
  - [x] grayscale çıktısında 3 kanal birbirine eşit
  - [x] val/test transform'u aynı girdide aynı sonucu veriyor
  - [x] normalizasyon istatistiklerinde test görüntüsü yok

**Bitti:** testler geçiyor, figür kontrol edildi, parametreler `docs/`'ta belgelendi.

### B3 — Sıfırdan modeller
- [x] Baseline CNN: 4 conv bloğu (Conv–BN–ReLU–MaxPool), global average pooling, 20 sınıflı FC.
- [x] Compact residual CNN: yaklaşık 4 residual blok, 1M'den az parametre.
- [x] Testler:
  - [x] sahte bir batch ile çıktı boyutu `(N, 20)`
  - [x] forward ve backward geçişleri çalışıyor
  - [x] parametre sayısı raporlanıyor

**Bitti:** testler geçiyor, mimari ve parametre sayıları belgelendi.

### B4 — E1, sıfırdan modeller (CE ve class-weighted CE dahil)
- [x] Küçük bir alt kümeyle duman testi: loss düşüyor, boyutlar ve etiketler doğru.
- [x] Baseline'da standart CE ile class-weighted CE karşılaştırması:
  - aynı model ve aynı ayarlar
  - ağırlıklar yalnızca `train` bölümündeki sınıf sayılarından hesaplanır
  - val macro-F1'i yüksek olan seçilir ve sonraki bütün deneylerde sabit tutulur
  - weighted sampler kullanılmaz, iki yöntem birleştirilmez
- [x] Seçilen loss ile baseline ve residual CNN, her biri 3 seed.

**Bitti:**
- en iyi checkpoint'ler val macro-F1'e göre kaydedildi
- loss/metrik eğrileri üretildi
- `experiment_log.md` güncellendi
- loss kararı `docs/dataset_decisions.md` D3 bölümüne işlendi

Not: nihai karşılaştırmalar, onaylanan yeni checkpoint kuralıyla tekrarlanan `e1sel_*` koşularını kullanır. Loss kararı bu koşularla yeniden verildi ve `ce` olarak kaldı (`docs/dataset_decisions.md` D3).

### B5 — E4, color augmentation
- [x] Modeller: baseline, residual ve EfficientNetB0. EfficientNetB0 A'nın fabrikasından gelir.
- [x] Her model ColorJitter açık ve kapalı olarak eğitilir; bunun dışındaki her şey referans koşulla aynı.
- [x] Değerlendirme iki testte yapılır:
  - temiz test
  - renk kaydırılmış test: sabit seed'li, deterministik bir renk kaydırması
- [x] Değerlendirme test üzerinde yalnızca en sonda bir kez yapılır.

**Bitti:** sonuç tablosu (macro-F1, accuracy) ve kısa yorum `docs/` altında.

Not: ColorJitter koşuları yeni checkpoint kuralıyla `e4sel_*` olarak tekrarlandı (`docs/e4_color_augmentation.md`). Resmî test değerlendirmesi bir kez yapıldı (`docs/test_results.md`).

### B6 — Benzer türler arası hata analizi
- [x] Aile bazında confusion matrix'ler: elma, armut, kiraz, limon, üzüm, şeftali/nektarin.
- [x] EDA'daki zor çiftlerin incelenmesi (`docs/eda_report.md` §2):
  - Peach–Nectarine
  - Lemon–Lemon Meyer
  - Golden–Granny Smith
  - Golden–Pear Williams
  - Cherry 1–Plum
  - Grape Blue–Plum
- [x] Yanlış sınıflandırılan örneklerden bir görüntü ızgarası.
- [x] RGB ve grayscale modellerin hata farkları (A'nın E2 sonuçlarıyla).
- [x] Kontrollü arka planın genellemeyi nasıl sınırladığına dair kısa bir tartışma.

**Bitti:** şekiller `reports/figures/` altında, metin rapora hazır.

Not: analiz 2026-12-08'de güncel koşuların kayıtlı validation tahminleriyle yeniden üretildi (`docs/error_analysis.md`).

### B7 — Rapor ve sunum (A ile ortak)
- [ ] B'nin bölümleri: veri hattı ve transform'lar, sıfırdan modeller, E4, hata analizi.
- [ ] Sunumda kendi kısımları.
