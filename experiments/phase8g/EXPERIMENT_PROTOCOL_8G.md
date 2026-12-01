# Protokol Eksperimen Fase 8G

## Pertanyaan penelitian

Apakah GB-PLST meningkatkan strict entity-level micro-F1 secara stabil dibandingkan GOLD-only dan hard pseudo-label pada NER Banyumasan dalam anggaran komputasi yang sama?

## Hipotesis

- Hard pseudo-label menurunkan recall karena false-negative pseudo-`O`.
- Masking saja tidak cukup ketika pseudo-data mendominasi GOLD.
- Kombinasi pseudo-`O` masking dan GOLD–pseudo balancing meningkatkan stabilitas precision–recall dan kinerja kelas langka.

## Variabel tetap

- Model/checkpoint awal: `FacebookAI/xlm-roberta-base`
- Seeds: 13, 21, 42, 87, 100
- Learning rate: 2e-5
- Effective batch size: 16
- Max sequence length: 256
- Weight decay: 0.01
- Warmup ratio: 0.10
- Max optimization steps: 600
- Evaluation interval: 100 steps
- Validation split dan label set identik

## Analisis

Perbandingan memakai pasangan seed yang sama. Laporan utama mencakup mean±SD, 95% CI, paired t-test, exact Wilcoxon, Holm correction, Cohen's dz, paired bootstrap CI, serta win/tie/loss. Dengan hanya lima seed, effect size dan konsistensi arah selisih harus dibaca bersama p-value.

## Aturan keputusan

GB-PLST dapat dipilih sebagai metode final bila secara rata-rata memperbaiki hard pseudo-label, menunjukkan arah yang konsisten terhadap GOLD-only, dan tidak memperoleh kenaikan hanya dengan mengorbankan ORG/MISC secara besar. Test set tetap terkunci sampai seluruh keputusan metode dibekukan.
