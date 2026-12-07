# Resmî test sonuçları — nihai değerlendirme

Durum (2026-12-07): resmî test değerlendirmesi tamamlandı. Bu doküman yalnızca resmî test sonuçlarını içerir. Eğitim ve validation sonuçları ile her deneyin ayrıntılı ayarları [deney günlüğünde](experiment_log.md).

## Protokol

- **Test seti:** Fruits-360 `Test/` klasörü, seçilen 20 sınıf, 3.552 görüntü (sınıf başına 143–328). Orijinal klasör değiştirilmedi. Test dosyalarının hiçbiri train veya val içinde değil (`splits/split.csv`).
- **Kullanım:** Test seti yalnızca nihai değerlendirme için, bütün modeller ve checkpoint'ler sabitlendikten sonra kullanıldı. Hiçbir eğitim, normalizasyon istatistiği, model seçimi veya hiperparametre kararı test setine dayanmıyor. Her checkpoint ve koşul çifti 2026-12-07'de bir kez değerlendirildi; değerlendirmeler yeniden çalıştırılmadı. Test sonuçlarına bakılarak model seçilmedi, checkpoint değiştirilmedi, yeniden eğitim veya hiperparametre ayarı yapılmadı.
- **Komut:** `python -m fruitcls.evaluate --run <koşu> --split test --final`. Çapraz koşullarda buna `--set data.color=gray --tag gray`, `--set data.resolution=64 --tag res64`, `--set data.resolution=32 --tag res32` veya `--set data.color_shift=e4 --tag colorshift` eklendi. 76 değerlendirme tek süreçte ve tek bir `caffeinate` oturumunda çalıştı. Her değerlendirmeden sonra çıktı dosyaları ve `results/test_evaluations.csv` kaydı doğrulandı.
- **Koşullar:** validation değerlendirmelerinin aynısı. Normalizasyon her modelin kendi eğitim istatistikleriyle yapıldı: sıfırdan modellerde eğitim koşulunun train split istatistikleri, pretrained modellerde ImageNet mean/std. Tanısal normalizasyon (`--stats-source evaluated`) yalnızca val'de kullanılabilir ve test için kullanılmadı.
- **Dahil edilmeyenler:** weighted CE koşuları (`e1sel_baseline_rgb_weighted_ce_s*`; loss kararı val'de CE lehine verildi) ve eski checkpoint kuralıyla seçilen `e1_*` / `e4_*` koşuları.
- **Raporlama:** sıfırdan modellerde üç seed ortalaması ± örnek standart sapma, pretrained modellerde tek seed (seed 0) sonucu. Eşleştirilmiş farklar aynı model ve aynı seed'in referans koşuluna göredir. Macro-F1 ana metriktir; accuracy ve sınıf dengeli NLL ek metriklerdir (tanım: [deney günlüğü](experiment_log.md), `docs/interface.md` §5).
- **Kaynak:** tablolar ve Şekil 23–27, `python -m fruitcls.test_report` ile `results/runs/*/eval/test*/` klasörlerinden ve `results/test_evaluations.csv` dosyasından üretildi (`reports/error_analysis/test_*.csv`). Bu kod hiçbir modeli değerlendirmez ve test görüntülerini okumaz; yalnızca kayıtlı çıktıları okur ve aralarındaki tutarlılığı denetler.
- **Doğrulama kapsamı:** `test_report.py` her değerlendirmede accuracy, macro-F1, confusion matrix ve `per_class.csv` içindeki sınıf bazlı precision, recall, F1 ve support değerlerini `predictions.csv` dosyasından yeniden hesaplar ve kayıtlı değerlerle karşılaştırır (sınıf bazlı değerler için 6 ondalık yuvarlama sınırı içinde). **Sınıf dengeli NLL ve sınıf bazlı NLL bağımsız olarak doğrulanamaz:** `evaluate.py` olasılıkları veya logit'leri kaydetmez ve `predictions.csv` dosyaları yalnızca hedef ve tahmin sınıflarını (`target`, `pred`) içerir. NLL için yalnızca iç tutarlılık denetlenir: `metrics.json` içindeki `nll_prob_eps` değerinin `evaluate.py` ile aynı olması (1e-12), sınıf bazlı NLL değerlerinin sonlu ve 0 ile −log(1e-12) arasında olması ve ortalamalarının `balanced_nll` ile eşleşmesi. Raporlanan NLL değerleri değerlendirme sırasında hesaplanan değerlerdir; bağımsız yeniden hesaplama checkpoint'lerin test görüntülerinde yeniden çalıştırılmasını gerektirirdi ve bu yapılmadı.

| Grup | Checkpoint'ler | Test koşulları | Değerlendirme |
|---|---|---|---:|
| Sıfırdan RGB referansları | `e1sel_{baseline,residual}_rgb_ce_s{0,1,2}` (6) | temiz, gri (E2b), 64 px ve 32 px (E3b), renk kaydırılmış (E4, ColorJitter kapalı) | 30 |
| Sıfırdan E2a | `e2_{baseline,residual}_gray_ce_s{0,1,2}` (6) | gri (kendi koşulu) | 6 |
| Sıfırdan E3a | `e3_{baseline,residual}_res{64,32}_ce_s{0,1,2}` (12) | kendi çözünürlüğü | 12 |
| Sıfırdan E4, ColorJitter açık | `e4sel_{baseline,residual}_rgb_jitter_ce_s{0,1,2}` (6) | temiz, renk kaydırılmış | 12 |
| EfficientNetB0 RGB | `e2_efficientnet_b0_rgb_ce_s0` (1) | temiz, gri, 64 px, 32 px, renk kaydırılmış | 5 |
| MobileNetV2 ve ResNet50 RGB | `e2_{mobilenet_v2,resnet50}_rgb_ce_s0` (2) | temiz, gri | 4 |
| Pretrained E2a | `e2_{mobilenet_v2,efficientnet_b0,resnet50}_gray_ce_s0` (3) | gri (kendi koşulu) | 3 |
| EfficientNetB0 E3a | `e3_efficientnet_b0_res{64,32}_ce_s0` (2) | kendi çözünürlüğü | 2 |
| EfficientNetB0 E4, ColorJitter açık | `e4sel_efficientnet_b0_rgb_jitter_ce_s0` (1) | temiz, renk kaydırılmış | 2 |
| Toplam | 39 checkpoint | | 76 |

## E1 — Mimari karşılaştırması (temiz RGB test)

| Model | Seed | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL |
|---|---:|---:|---:|---:|
| Baseline CNN | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003060 ± 0.001037 |
| Compact Residual CNN | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003081 ± 0.002333 |
| MobileNetV2 | 1 (seed 0) | 1.000000 | 1.000000 | 0.000021 |
| EfficientNetB0 | 1 (seed 0) | 1.000000 | 1.000000 | 0.000200 |
| ResNet50 | 1 (seed 0) | 1.000000 | 1.000000 | 0.000461 |

- **Doygunluk:** dokuz RGB checkpoint'inin hepsi temiz testteki 3.552 görüntünün hepsini doğru sınıflandırdı (macro-F1 ve accuracy 1,0). Bu koşulda mimariler macro-F1 veya accuracy ile ayrılamıyor.
- **NLL:** pretrained modellerde 0,000021–0,000461, sıfırdan modellerde 0,003060 ± 0,001037 (baseline) ve 0,003081 ± 0,002333 (residual). Bu fark tek başına bir modelin üstünlüğünü kanıtlamaz:
  - Bütün modeller bütün görüntüleri doğru sınıflandırıyor; fark yalnızca doğru sınıfa verilen olasılığın büyüklüğünde.
  - Pretrained sonuçlar tek seed'e dayanıyor; seed varyansı bilinmiyor.
  - Pretrained ve sıfırdan modeller farklı giriş boyutu (224 ve 100 px), normalizasyon ve eğitim reçetesiyle eğitildi; fark ön eğitime veya mimariye bağlanamaz.

## E2 — Grayscale

E2a'da gri eğitilen modeller gri testte, E2b'de RGB referans checkpoint'leri gri testte değerlendirildi. E2b'de normalizasyon RGB eğitim istatistikleriyle yapıldı. Eşleştirilmiş farklar aynı model ve seed'in temiz RGB test sonucuna göredir. Şekil: [Şekil 23](../reports/figures/23_test_e2_grayscale.png).

### E2a — Gri eğitim, gri test

| Model | Seed | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL | Eşleştirilmiş ΔF1 | Eşleştirilmiş Δaccuracy | Eşleştirilmiş ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 3 | 0.980822 ± 0.008439 | 0.980950 ± 0.006881 | 0.060171 ± 0.020920 | −0.019178 ± 0.008439 | −0.019050 ± 0.006881 | +0.057111 ± 0.021587 |
| Compact Residual CNN | 3 | 0.987499 ± 0.004655 | 0.986299 ± 0.005117 | 0.031144 ± 0.004849 | −0.012501 ± 0.004655 | −0.013701 ± 0.005117 | +0.028063 ± 0.005575 |
| MobileNetV2 | 1 (seed 0) | 0.992479 | 0.991836 | 0.020769 | −0.007521 | −0.008164 | +0.020748 |
| EfficientNetB0 | 1 (seed 0) | 0.999390 | 0.999437 | 0.002638 | −0.000610 | −0.000563 | +0.002438 |
| ResNet50 | 1 (seed 0) | 0.999695 | 0.999718 | 0.000852 | −0.000305 | −0.000282 | +0.000390 |

### E2b — RGB checkpoint'leri gri test üzerinde

| Model | Seed | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL | Eşleştirilmiş ΔF1 | Eşleştirilmiş Δaccuracy | Eşleştirilmiş ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 3 | 0.211225 ± 0.035008 | 0.320852 ± 0.033269 | 3.472997 ± 0.222001 | −0.788775 ± 0.035008 | −0.679148 ± 0.033269 | +3.469936 ± 0.221290 |
| Compact Residual CNN | 3 | 0.171236 ± 0.037039 | 0.298893 ± 0.010876 | 4.410471 ± 0.116589 | −0.828764 ± 0.037039 | −0.701107 ± 0.010876 | +4.407390 ± 0.117749 |
| MobileNetV2 | 1 (seed 0) | 0.418357 | 0.494651 | 3.240982 | −0.581643 | −0.505349 | +3.240961 |
| EfficientNetB0 | 1 (seed 0) | 0.528915 | 0.573480 | 1.715082 | −0.471085 | −0.426520 | +1.714881 |
| ResNet50 | 1 (seed 0) | 0.498350 | 0.549268 | 2.249118 | −0.501650 | −0.450732 | +2.248657 |

### Grayscale yorumu

- **E2a:** gri eğitim ve gri testte macro-F1 bütün modellerde RGB referansının biraz altında kaldı. Sıfırdan modellerin altı seed'inin hepsinde F1 düştü (−0,027168 ile −0,008783 arası) ve NLL yükseldi. Pretrained modellerde kayıp daha küçük (−0,007521, −0,000610 ve −0,000305), fakat bu değerler tek seed'e dayanıyor ve eğitim koşulları sıfırdan modellerle aynı değil.
- **E2b:** RGB ile eğitilmiş checkpoint'ler gri testte büyük ölçüde başarısız oldu: sıfırdan modellerde F1 0,171236–0,211225 (ortalama), pretrained modellerde 0,418357–0,528915. Pretrained değerler daha yüksek olsa da bu fark yalnızca ön eğitime bağlanamaz (giriş boyutu, normalizasyon ve reçete farklı; tek seed).
- **E2a ile E2b birlikte:** iki deneyde de test görüntüleri aynı gri görüntülerdir. Gri eğitilen modeller RGB referansına yakın kaldı, RGB ile eğitilen checkpoint'ler ise belirgin biçimde düştü. Bu, yalnızca bu veri seti ve bu eğitim reçeteleri için bir gözlemdir; farkın mekanizması ayrıca test edilmedi.

## E3 — Düşük çözünürlük

E3a'da modeller 64 veya 32 px'te eğitilip aynı çözünürlükte test edildi; E3b'de 100 px RGB referans checkpoint'leri 64 ve 32 px test görüntülerinde değerlendirildi. Görüntüler PIL `BOX` ile küçültülüp bilinear ile modelin giriş boyutuna (sıfırdan 100 px, pretrained 224 px) büyütüldü. E3 pretrained tarafta yalnızca EfficientNetB0 ile yapıldı. Şekil: [Şekil 24](../reports/figures/24_test_e3_resolution.png).

### E3a — Düşük çözünürlükte eğitim ve test

| Model | Çözünürlük | Seed | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL | Eşleştirilmiş ΔF1 | Eşleştirilmiş ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 64 px | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.001039 ± 0.000351 | 0.000000 ± 0.000000 | −0.002021 ± 0.000915 |
| Baseline CNN | 32 px | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.001959 ± 0.000775 | 0.000000 ± 0.000000 | −0.001101 ± 0.001519 |
| Compact Residual CNN | 64 px | 3 | 0.999736 ± 0.000458 | 0.999718 ± 0.000488 | 0.010838 ± 0.014295 | −0.000264 ± 0.000458 | +0.007757 ± 0.014500 |
| Compact Residual CNN | 32 px | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000990 ± 0.000270 | 0.000000 ± 0.000000 | −0.002091 ± 0.002503 |
| EfficientNetB0 | 64 px | 1 (seed 0) | 1.000000 | 1.000000 | 0.000228 | 0.000000 | +0.000027 |
| EfficientNetB0 | 32 px | 1 (seed 0) | 1.000000 | 1.000000 | 0.001134 | 0.000000 | +0.000933 |

### E3b — 100 px modeller düşük çözünürlüklü testte

| Model | Çözünürlük | Seed | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL | Eşleştirilmiş ΔF1 | Eşleştirilmiş ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 64 px | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004094 ± 0.000925 | 0.000000 ± 0.000000 | +0.001033 ± 0.000361 |
| Baseline CNN | 32 px | 3 | 0.936518 ± 0.016344 | 0.950920 ± 0.013707 | 0.164788 ± 0.024323 | −0.063482 ± 0.016344 | +0.161728 ± 0.023512 |
| Compact Residual CNN | 64 px | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004051 ± 0.004267 | 0.000000 ± 0.000000 | +0.000970 ± 0.002139 |
| Compact Residual CNN | 32 px | 3 | 0.990718 ± 0.016077 | 0.990616 ± 0.016254 | 0.024857 ± 0.033021 | −0.009282 ± 0.016077 | +0.021776 ± 0.030975 |
| EfficientNetB0 | 64 px | 1 (seed 0) | 1.000000 | 1.000000 | 0.000935 | 0.000000 | +0.000734 |
| EfficientNetB0 | 32 px | 1 (seed 0) | 0.824153 | 0.830800 | 0.467648 | −0.175847 | +0.467448 |

### Çözünürlük yorumu

- **E3a:** düşük çözünürlükte eğitilip aynı çözünürlükte test edilen modeller doygun kaldı. Tek istisna `e3_residual_res64_ce_s2`: 3 hata (Pear Red 1 → Nectarine 1), F1 0,999207. Bu koşullarda modeller F1 ile ayrılamıyor.
- **E3b 64 px:** 100 px modeller 64 px testte de doygun kaldı.
- **E3b 32 px:** F1 baseline'da 0,936518 ± 0,016344 (seed'ler 0,919673–0,952310), residual'da 0,990718 ± 0,016077 (seed'ler 0,972153, 1,000000 ve 1,000000), EfficientNetB0'da 0,824153. Eğitim çözünürlüğünün test çözünürlüğüyle eşleştiği E3a'ya göre fark (E3a − E3b, 32 px) baseline'da +0,063482 ± 0,016344, residual'da +0,009282 ± 0,016077, EfficientNetB0'da +0,175847.
- **Yorum sınırı:** EfficientNetB0'ın 32 px'te daha düşük kalması tek seed'e dayanıyor. Pretrained girişte 32 px görüntü yaklaşık 7 kat, sıfırdan modellerde yaklaşık 3 kat büyütülüyor; bu farkın etkisi ayrıca test edilmedi. Bu nedenle EfficientNetB0'ın düşük çözünürlüğe genel olarak daha duyarlı olduğu iddia edilmez.

## E4 — ColorJitter

ColorJitter kapalı koşul RGB referans checkpoint'leridir (`e1sel_*`, `e2_efficientnet_b0_rgb_ce_s0`); açık koşul `e4sel_*` koşularıdır. Renk kaydırma, validation'daki sabit `e4` dönüşümünün aynısıdır (parlaklık × 0,803125, doygunluk × 0,703752, hue +0,113751 tur). E4 pretrained tarafta yalnızca EfficientNetB0 ile yapıldı. Şekil: [Şekil 25](../reports/figures/25_test_e4_colorshift.png).

| Model | Seed | ColorJitter | Test koşulu | Test macro-F1 | Test accuracy | Sınıf dengeli test NLL |
|---|---:|---|---|---:|---:|---:|
| Baseline CNN | 3 | kapalı | temiz | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003060 ± 0.001037 |
| Baseline CNN | 3 | kapalı | renk kaydırılmış | 0.277781 ± 0.029153 | 0.351258 ± 0.022350 | 5.090027 ± 0.621970 |
| Baseline CNN | 3 | açık | temiz | 0.999085 ± 0.000807 | 0.999155 ± 0.000745 | 0.007204 ± 0.002856 |
| Baseline CNN | 3 | açık | renk kaydırılmış | 0.537191 ± 0.051754 | 0.584835 ± 0.049888 | 1.135732 ± 0.195302 |
| Compact Residual CNN | 3 | kapalı | temiz | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003081 ± 0.002333 |
| Compact Residual CNN | 3 | kapalı | renk kaydırılmış | 0.117443 ± 0.025991 | 0.222222 ± 0.022249 | 8.201714 ± 1.018609 |
| Compact Residual CNN | 3 | açık | temiz | 0.995037 ± 0.008597 | 0.995495 ± 0.007802 | 0.035229 ± 0.054747 |
| Compact Residual CNN | 3 | açık | renk kaydırılmış | 0.348375 ± 0.094458 | 0.405781 ± 0.073238 | 2.367066 ± 0.820470 |
| EfficientNetB0 | 1 (seed 0) | kapalı | temiz | 1.000000 | 1.000000 | 0.000200 |
| EfficientNetB0 | 1 (seed 0) | kapalı | renk kaydırılmış | 0.598927 | 0.651182 | 1.329440 |
| EfficientNetB0 | 1 (seed 0) | açık | temiz | 1.000000 | 1.000000 | 0.000793 |
| EfficientNetB0 | 1 (seed 0) | açık | renk kaydırılmış | 0.930252 | 0.928773 | 0.156784 |

| Model | Karşılaştırma | Eşleştirilmiş ΔF1 | Eşleştirilmiş Δaccuracy | Eşleştirilmiş ΔNLL |
|---|---|---:|---:|---:|
| Baseline CNN | açık − kapalı, renk kaydırılmış test | +0.259411 ± 0.067279 | +0.233577 ± 0.060209 | −3.954295 ± 0.759179 |
| Baseline CNN | açık − kapalı, temiz test | −0.000915 ± 0.000807 | −0.000845 ± 0.000745 | +0.004143 ± 0.003859 |
| Baseline CNN | kaydırılmış − temiz, kapalı | −0.722219 ± 0.029153 | −0.648742 ± 0.022350 | +5.086967 ± 0.622742 |
| Baseline CNN | kaydırılmış − temiz, açık | −0.461894 ± 0.052561 | −0.414321 ± 0.050632 | +1.128528 ± 0.198133 |
| Compact Residual CNN | açık − kapalı, renk kaydırılmış test | +0.230933 ± 0.117463 | +0.183559 ± 0.089798 | −5.834648 ± 1.565217 |
| Compact Residual CNN | açık − kapalı, temiz test | −0.004963 ± 0.008597 | −0.004505 ± 0.007802 | +0.032148 ± 0.052646 |
| Compact Residual CNN | kaydırılmış − temiz, kapalı | −0.882557 ± 0.025991 | −0.777778 ± 0.022249 | +8.198633 ± 1.020168 |
| Compact Residual CNN | kaydırılmış − temiz, açık | −0.646661 ± 0.085903 | −0.589715 ± 0.065525 | +2.331837 ± 0.766544 |
| EfficientNetB0 | açık − kapalı, renk kaydırılmış test | +0.331325 | +0.277590 | −1.172656 |
| EfficientNetB0 | açık − kapalı, temiz test | 0.000000 | 0.000000 | +0.000593 |
| EfficientNetB0 | kaydırılmış − temiz, kapalı | −0.401073 | −0.348818 | +1.329239 |
| EfficientNetB0 | kaydırılmış − temiz, açık | −0.069748 | −0.071227 | +0.155990 |

### ColorJitter yorumu

- **Renk kaydırılmış test:** ColorJitter açık koşulun macro-F1'i kapalı koşulunkinden yüksekti: baseline +0,259411 ± 0,067279, residual +0,230933 ± 0,117463, EfficientNetB0 +0,331325. Sıfırdan modellerin altı seed'inin hepsinde fark pozitif (+0,098258 ile +0,321675 arası).
- **Kalan kayıp:** ColorJitter açıkken de renk kaydırılmış test temiz testin belirgin altında kaldı (kaydırılmış − temiz: baseline −0,461894 ± 0,052561, residual −0,646661 ± 0,085903, EfficientNetB0 −0,069748).
- **Temiz test:** ColorJitter açık koşulda temiz test F1'i baseline'da −0,000915 ± 0,000807, residual'da −0,004963 ± 0,008597 değişti; EfficientNetB0'da değişmedi. Residual'daki fark tek bir seed'den geliyor (`e4sel_residual_rgb_jitter_ce_s0`, F1 0,985110).
- **Değişkenlik:** residual açık koşulun kaydırılmış testteki seed değerleri 0,239790, 0,411572 ve 0,393764; üç seed'le bu yayılımın güvenilir tahmini yapılamaz.
- **Yorum sınırı:** renk kaydırma tek ve sabit bir yapay dönüşümdür. Sonuçlar bu dönüşüm altındaki gözlemlerdir; ColorJitter'ın gerçek ışık veya kamera değişikliklerine karşı dayanıklılık sağladığı iddia edilmez. İstatistiksel anlamlılık testi yapılmadı.

## Sınıf bazlı hatalar ve confusion matrix bulguları

Sayılar confusion matrix'lerden alınmıştır. Sıfırdan modellerde üç seed toplamıdır ve "x / y" biçiminde y, ilgili sınıfın üç seed'deki toplam test görüntüsüdür; pretrained modellerde tek koşudur. Şekil: [Şekil 26](../reports/figures/26_test_per_class_f1.png) (sıfırdan modellerde sınıf F1'i üç seed ortalaması). Bütün çiftler `reports/error_analysis/test_confusions.csv` dosyasında.

- **Temiz RGB, E3a ve E3b 64 px:** RGB referanslarında ve E3b 64 px'te hiç hata yok; E3a'da tek hata grubu `e3_residual_res64_ce_s2` koşusundaki 3 Pear Red 1 → Nectarine 1 tahmini.
- **E2a (gri → gri):**
  - Baseline: 203 hata; Peach 1 → Nectarine 1 94 / 492 ve Cherry Rainier 1 → Grape White 1 73 / 738.
  - Residual: 146 hata, çoğu Cherry Rainier 1'den (→ Lemon 1 59, → Pear Williams 1 36, → Grape White 1 19 ve → Lemon Meyer 1 19; toplam görüntü 738).
  - MobileNetV2: 29 hata; Cherry Rainier 1 → Grape White 1 16 / 246 ve Nectarine 1 → Pear Red 1 12 / 164. EfficientNetB0: 2 hata (Nectarine 1 → Peach 1). ResNet50: 1 hata (Nectarine 1 → Peach 1).
  - EDA'da gri görüntüler için öngörülen Golden–Granny Smith, Lemon–Lemon Meyer ve Cherry 1–Plum çiftleri E2a ve E2b testlerinde birbirine hiç karışmadı (her iki yönde 0).
- **E2b (RGB → gri):** yanlış tahminler en çok Grape Blue 1'de toplandı: baseline 4.125, residual 2.009, MobileNetV2 1.223, EfficientNetB0 702, ResNet50 979 yanlış atama. Residual'da Apple Red Delicious 1 (1.996) ve Pear Williams 1 (1.631) de büyük birer toplama noktası. Lemon 1, Lemon Meyer 1 ve Nectarine 1'in ortalama F1'i beş modelin hepsinde 0,05'in altında.
- **E3b 32 px:**
  - Baseline: 523 hata; Strawberry 1 → Pear Red 1 208 / 492, Strawberry 1 → Banana 1 128 / 492.
  - Residual: 100 hata; Strawberry 1 → Pear Red 1 64 / 492, Nectarine 1 → Pear Red 1 33 / 492.
  - EfficientNetB0: 601 hata; Pear Red 1 → Strawberry 1 133 / 222, Pear Williams 1 → Banana 1 123 / 166, Lemon 1 → Banana 1 109 / 164.
- **E4, ColorJitter kapalı, renk kaydırılmış test:** baseline'da 6.913, residual'da 8.288, EfficientNetB0'da 1.239 hata. Bazı sınıflar tamamen başka bir sınıfa kaydı: ör. sıfırdan modellerin ikisinde de Lemon Meyer 1 → Apple Granny Smith 1 498 / 498 ve Grape White 1 → Mango 1 498 / 498; EfficientNetB0'da Kiwi 1 → Avocado 1 156 / 156.
- **E4, ColorJitter açık, renk kaydırılmış test:** baseline'da 4.424, residual'da 6.332, EfficientNetB0'da 253 hata.
  - Cherry Rainier 1 → Grape White 1 açık koşulda da sürdü: baseline 281 / 738 (kapalı 606 / 738), residual 240 / 738 (kapalı 344 / 738), EfficientNetB0 162 / 246 (kapalı 214 / 246).
  - Açık koşulda bazı hatalar azalırken başkaları ortaya çıktı: baseline'da Pear Red 1 → Apple Golden 1 560 / 666 ve Kiwi 1 → Avocado 1 439 / 468.
- **E4, ColorJitter açık, temiz test:** baseline'da 9 hata (Nectarine 1 → Peach 1), residual'da 48 hata; residual hatalarının 47'si `e4sel_residual_rgb_jitter_ce_s0` koşusunda Peach 1 → Nectarine 1.
- **Peach 1 ve Nectarine 1:** EDA'ya göre en zor aile içi çift ve iki renk modunda da zor (`docs/eda_report.md`). Temiz RGB testte hiç karışmadı; E2a, E2b, ColorJitter açık temiz ve ColorJitter açık kaydırılmış koşullarda karışmalar görüldü.

## Validation–test karşılaştırması

Aynı checkpoint ve aynı koşulun validation ve test sonuçları karşılaştırıldı. Validation değerleri deney günlüğündeki değerlerin aynısıdır. Test − val farkı önce her checkpoint için hesaplandı, sonra seed'ler üzerinden ortalandı. Şekil: [Şekil 27](../reports/figures/27_test_vs_validation.png). Tam tablo (accuracy dahil): `reports/error_analysis/test_val_comparison_summary.csv`.

| Model | Koşul | Val macro-F1 | Test macro-F1 | Test − val ΔF1 | Test − val ΔNLL |
|---|---|---:|---:|---:|---:|
| Baseline CNN | RGB → RGB | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.000835 ± 0.000435 |
| Baseline CNN | E2a gri → gri | 0.977979 ± 0.010928 | 0.980822 ± 0.008439 | +0.002843 ± 0.017554 | −0.001079 ± 0.040583 |
| Baseline CNN | E2b RGB → gri | 0.199552 ± 0.021349 | 0.211225 ± 0.035008 | +0.011673 ± 0.031072 | +0.046489 ± 0.081467 |
| Baseline CNN | E3a 64 → 64 px | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.001909 ± 0.000644 |
| Baseline CNN | E3a 32 → 32 px | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.004517 ± 0.002111 |
| Baseline CNN | E3b 100 → 64 px | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.010060 ± 0.000419 |
| Baseline CNN | E3b 100 → 32 px | 0.913893 ± 0.023192 | 0.936518 ± 0.016344 | +0.022626 ± 0.012220 | −0.034429 ± 0.016238 |
| Baseline CNN | E4 kapalı, kaydırılmış | 0.258928 ± 0.033413 | 0.277781 ± 0.029153 | +0.018852 ± 0.007797 | −0.221900 ± 0.071482 |
| Baseline CNN | E4 açık, temiz | 1.000000 ± 0.000000 | 0.999085 ± 0.000807 | −0.000915 ± 0.000807 | +0.000350 ± 0.001516 |
| Baseline CNN | E4 açık, kaydırılmış | 0.588223 ± 0.091779 | 0.537191 ± 0.051754 | −0.051032 ± 0.044205 | +0.099109 ± 0.043248 |
| Compact Residual CNN | RGB → RGB | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.001469 ± 0.002620 |
| Compact Residual CNN | E2a gri → gri | 0.989693 ± 0.014412 | 0.987499 ± 0.004655 | −0.002193 ± 0.017529 | −0.006801 ± 0.017751 |
| Compact Residual CNN | E2b RGB → gri | 0.165813 ± 0.025747 | 0.171236 ± 0.037039 | +0.005423 ± 0.015848 | +0.040286 ± 0.023378 |
| Compact Residual CNN | E3a 64 → 64 px | 1.000000 ± 0.000000 | 0.999736 ± 0.000458 | −0.000264 ± 0.000458 | −0.007572 ± 0.007816 |
| Compact Residual CNN | E3a 32 → 32 px | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.003929 ± 0.003692 |
| Compact Residual CNN | E3b 100 → 64 px | 0.995908 ± 0.007088 | 1.000000 ± 0.000000 | +0.004092 ± 0.007088 | −0.010014 ± 0.013185 |
| Compact Residual CNN | E3b 100 → 32 px | 0.983658 ± 0.028305 | 0.990718 ± 0.016077 | +0.007060 ± 0.012228 | −0.030092 ± 0.032153 |
| Compact Residual CNN | E4 kapalı, kaydırılmış | 0.109031 ± 0.026416 | 0.117443 ± 0.025991 | +0.008412 ± 0.000620 | −0.321863 ± 0.107810 |
| Compact Residual CNN | E4 açık, temiz | 0.994282 ± 0.009904 | 0.995037 ± 0.008597 | +0.000754 ± 0.001307 | −0.008670 ± 0.014106 |
| Compact Residual CNN | E4 açık, kaydırılmış | 0.366134 ± 0.076420 | 0.348375 ± 0.094458 | −0.017759 ± 0.022005 | −0.030950 ± 0.108656 |
| MobileNetV2 | RGB → RGB | 1.000000 | 1.000000 | 0.000000 | −0.000168 |
| MobileNetV2 | E2a gri → gri | 0.983293 | 0.992479 | +0.009186 | −0.031350 |
| MobileNetV2 | E2b RGB → gri | 0.463186 | 0.418357 | −0.044829 | +0.047859 |
| EfficientNetB0 | RGB → RGB | 1.000000 | 1.000000 | 0.000000 | −0.000140 |
| EfficientNetB0 | E2a gri → gri | 0.991158 | 0.999390 | +0.008232 | −0.015245 |
| EfficientNetB0 | E2b RGB → gri | 0.498976 | 0.528915 | +0.029939 | +0.080940 |
| EfficientNetB0 | E3a 64 → 64 px | 1.000000 | 1.000000 | 0.000000 | −0.000182 |
| EfficientNetB0 | E3a 32 → 32 px | 1.000000 | 1.000000 | 0.000000 | −0.002479 |
| EfficientNetB0 | E3b 100 → 64 px | 1.000000 | 1.000000 | 0.000000 | −0.001550 |
| EfficientNetB0 | E3b 100 → 32 px | 0.828279 | 0.824153 | −0.004126 | +0.073569 |
| EfficientNetB0 | E4 kapalı, kaydırılmış | 0.599271 | 0.598927 | −0.000344 | −0.187773 |
| EfficientNetB0 | E4 açık, temiz | 1.000000 | 1.000000 | 0.000000 | +0.000487 |
| EfficientNetB0 | E4 açık, kaydırılmış | 0.911962 | 0.930252 | +0.018290 | −0.110432 |
| ResNet50 | RGB → RGB | 1.000000 | 1.000000 | 0.000000 | +0.000295 |
| ResNet50 | E2a gri → gri | 1.000000 | 0.999695 | −0.000305 | +0.000615 |
| ResNet50 | E2b RGB → gri | 0.477935 | 0.498350 | +0.020415 | +0.144655 |

- **Metrik düzeyi:** validation'da görülen etkilerin yönü testte de aynı: gri eğitimde küçük kayıp (E2a), RGB → gri geçişinde büyük kayıp (E2b), 64 px'te doygunluk ve 32 px E3b'de kayıp, renk kaydırılmış testte ColorJitter açık koşulun daha yüksek F1'i. Test − val macro-F1 farklarının çoğu ±0,03 içinde. En büyük farklar baseline'ın ColorJitter açık, kaydırılmış koşulunda −0,051032 ± 0,044205 ve MobileNetV2 E2b'de −0,044829.
- **Sınıf düzeyi:** toplam metrikler yakın olsa da hataların hangi sınıflarda yoğunlaştığı kısmen farklı. E2a'da validation'daki en sık sıfırdan model hatası Pear Williams 1 → Apple Golden 1 iken (baseline 30, residual 37; üç seed toplamı) testte baseline'da Peach 1 → Nectarine 1 (94) ve Cherry Rainier 1 → Grape White 1 (73), residual'da Cherry Rainier 1 → Lemon 1 (59) öne çıkıyor. EfficientNetB0 E3b 32 px'te validation'daki en sık hata Pear Red 1 → Banana 1 (49), testte Pear Red 1 → Strawberry 1 (133). Olası bir açıklama, validation'ın her videodan tek bir açı sektörünü, testin ise 2–3 açı bloğunu ve dağınık kareleri kapsamasıdır (`docs/dataset_decisions.md`); bu açıklama test edilmedi.
- Validation ile test arasındaki uyum, test setinin bağımsız bir genelleme ölçüsü olduğunu göstermez (bkz. Sınırlılıklar).

## Sınırlılıklar

- **Genelleme:** test görüntüleri train ve val ile aynı fiziksel meyvelerin başka açılardan çekilmiş kareleridir (her sınıf tek meyve, D5) ve arka plan kontrollüdür. EDA'ya göre 486 test görüntüsünün (%13,7) aynı sınıftan bir train görüntüsüne uzaklığı komşu kare mesafesi veya daha azdır; 1.114 görüntü (%31,4) bu mesafenin iki katı içindedir (`docs/eda_report.md`, `docs/dataset_decisions.md`). Test skorları bu nedenle iyimserdir ve yeni meyvelere, farklı arka planlara veya gerçek dünya koşullarına genelleme kanıtı olarak kullanılamaz.
- **Doygunluk:** temiz RGB, E3a ve E3b 64 px koşullarında macro-F1 ve accuracy 1,0'a veya çok yakınına ulaştı. Bu koşullarda modeller sınıflandırma metrikleriyle ayrılamıyor; NLL farkları tek başına model üstünlüğü kanıtı değildir.
- **Seed sayısı:** pretrained modellerde tek seed (0) var ve seed varyansı tahmin edilemez. Sıfırdan modellerde üç seed'in standart sapması kaba bir değişkenlik göstergesidir. İstatistiksel anlamlılık testi yapılmadı; bütün karşılaştırmalar betimseldir ve nedensellik iddiası taşımaz.
- **Eşit olmayan koşullar:** sıfırdan ve pretrained modeller farklı giriş boyutu (100 ve 224 px), normalizasyon (train istatistikleri ve ImageNet) ve eğitim reçetesiyle eğitildi. E3 ve E4'ün pretrained tarafı yalnızca EfficientNetB0'ı kapsıyor.
- **Yapay koşullar:** gri, BOX küçültme ve sabit renk kaydırma tek ve yapay dönüşümlerdir; gerçek kamera, ışık veya sıkıştırma bozulmalarını temsil etmez.
- **Tek kullanım:** test değerlendirmeleri bir kez yapıldı ve yeniden çalıştırılmadı. Bu sonuçlar model, checkpoint veya hiperparametre seçimi için kullanılmamalıdır.
