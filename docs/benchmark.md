# Model boyutu ve çıkarım süresi

Durum (2026-12-08): beş mimari aynı bilgisayarda ölçüldü. Komut `python -m fruitcls.benchmark`; çıktılar
`reports/benchmark/inference.csv` (bütün satırlar) ve `reports/benchmark/environment.json` (donanım ve yazılım).

## Protokol

- **Modeller:** her mimarinin final RGB referans checkpoint'i, seed 0: `e1sel_baseline_rgb_ce_s0`,
  `e1sel_residual_rgb_ce_s0`, `e2_mobilenet_v2_rgb_ce_s0`, `e2_efficientnet_b0_rgb_ce_s0`, `e2_resnet50_rgb_ce_s0`.
  Aynı mimarinin diğer koşuları (gri, düşük çözünürlük, ColorJitter, diğer seed'ler) aynı ağ yapısını ve aynı giriş
  boyutunu kullanır, bu yüzden boyutları ve süreleri aynıdır. E3'te 64 veya 32 px görüntüler model girişine (100 veya
  224 px) büyütüldüğü için hesaplama maliyeti de değişmez.
- **Donanım:** Apple M2, 16 GB, macOS 15.5, şarja takılı (`AC Power`); Python 3.11.2, torch 2.15.0, torchvision 0.29.2,
  torch CPU iş parçacığı sayısı 4 (varsayılan). Bütün ölçümler tek süreçte ve tek bir `caffeinate -is` oturumunda
  yapıldı (2026-12-08 03:22 UTC). Güç günlüğünde termal veya performans uyarısı kaydı yok.
- **Ölçülen:** yalnızca modelin ileri geçişi (`torch.inference_mode`, `eval` modu). Görüntü okuma ve ön işleme dahil
  değildir. Girdi, modelin giriş boyutunda sabit seed'li rastgele bir tensördür; hiçbir veri kullanılmadı.
- **Tekrar:** her model, cihaz (CPU, MPS) ve batch boyutu (1, 32) için 10 ısınma ve 50 ölçüm turu. Her tur
  `time.perf_counter` ile ölçüldü; MPS'te turun başında ve sonunda `torch.mps.synchronize()` çağrıldı. Raporlanan değer
  turların medyanıdır, `inference.csv` ayrıca çeyrekler arası aralığı (IQR) içerir.
- **Boyut:** checkpoint dosya boyutu (`best.pt`, MB = 10⁶ bayt) ve fp32 parametre belleği (parametre sayısı × 4 bayt).
  Parametre sayısı her koşunun `metrics.json` dosyasındaki `n_params` ile karşılaştırıldı ve aynıdır.

## Sonuçlar

| Model | Giriş | Parametre | Checkpoint (MB) | CPU, batch 1 (ms/görüntü) | CPU, batch 32 (ms/görüntü) | MPS, batch 1 (ms/görüntü) | MPS, batch 32 (ms/görüntü) | MPS, batch 32 (görüntü/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 100 px | 243.764 | 0,98 | 1,39 | 1,85 | 2,08 | 0,45 | 2.231 |
| Compact Residual CNN | 100 px | 270.740 | 1,11 | 4,64 | 5,82 | 1,85 | 0,75 | 1.334 |
| MobileNetV2 | 224 px | 2.249.492 | 9,22 | 24,17 | 37,21 | 5,94 | 2,15 | 465 |
| EfficientNetB0 | 224 px | 4.033.168 | 16,39 | 116,27 | 81,94 | 6,33 | 3,43 | 291 |
| ResNet50 | 224 px | 23.549.012 | 94,49 | 31,00 | 96,00 | 12,17 | 7,70 | 130 |

Bir ölçüm dışında IQR medyanın %13'ünden küçük, 20 ölçümün 18'inde %8'den küçük. İstisna Compact Residual CNN'in
MPS batch 1 ölçümü (IQR %39); bu değer kabaca yorumlanmalıdır.

## Yorum

- **Boyut:** sıfırdan modeller yaklaşık 1 MB; pretrained modeller 9 (MobileNetV2) ile 94 MB (ResNet50) arasında.
  ResNet50, Baseline CNN'den yaklaşık 97 kat daha fazla parametreye sahip.
- **Hız:** MPS'te batch 32 ile en hızlı model Baseline CNN (görüntü başına 0,45 ms), en yavaşı ResNet50 (7,70 ms).
  Pretrained modellerin daha yavaş olmasının bir nedeni de 224 px giriştir (100 px'e göre yaklaşık 5 kat piksel).
- **CPU'da batch etkisi:** bu bilgisayarda CPU'da batch 32, EfficientNetB0 dışındaki bütün modellerde görüntü başına
  süreyi kısaltmadı; ResNet50'de batch 1'in yaklaşık üç katı. Sonuç ayrı bir süreçte ve ters sırayla (önce batch 32)
  tekrarlandığında da aynı kaldı (ResNet50 95,8 ve 30,9 ms/görüntü; EfficientNetB0 83,4 ve 116,5 ms/görüntü). Nedeni
  ayrıca incelenmedi; değerler bu donanım ve bu torch sürümü için ölçülen değerlerdir.
- **Doğruluk ile birlikte:** temiz RGB testte beş model de macro-F1 1,000'e ulaştı (`docs/test_results.md`). Bu koşulda
  en küçük ve en hızlı model daha büyük modellerden kötü değildir; farklar gri, düşük çözünürlük ve renk kaydırma
  koşullarında ortaya çıkar.

## Sınırlılıklar

- Ölçümler tek bir bilgisayara aittir; başka donanımda mutlak değerler ve modellerin sırası değişebilir.
- Ön işleme ve görüntü okuma ölçülmedi; demo kullanımında toplam süre daha uzundur.
- MPS süreleri GPU çekirdek başlatma maliyetini içerir; batch 1'de bu maliyet baskındır.
