# Protokol Fase 8H — Final Locked-Test Evaluation

## Status eksperimen

Fase 8H adalah evaluasi konfirmatori final. Metode, seed, hyperparameter, data, dan aturan pelaporan telah dibekukan dalam `FINAL_METHOD_LOCK.json` sebelum nilai test dilihat. Fase ini bukan tahap pengembangan metode.

## Pertanyaan penelitian

Apakah GB-PLST mempertahankan atau meningkatkan strict entity-level micro-F1 terhadap supervised GOLD-only pada test set Banyumasan yang benar-benar belum digunakan untuk pemilihan metode?

## Kondisi dan run

- Kondisi: `gold_only` dan `gb_plst`.
- Seed berpasangan: 13, 21, 42, 87, dan 100.
- Total: 10 run.
- Model: `FacebookAI/xlm-roberta-base`.
- Checkpoint terbaik dipilih hanya menggunakan validation strict entity-level micro-F1.
- Test baru dievaluasi setelah training dan pemilihan checkpoint selesai.

## Variabel tetap

- Learning rate: 2e-5.
- Batch size: 8; gradient accumulation: 2; effective batch size: 16.
- Maksimum langkah optimisasi: 600.
- Evaluasi validation setiap 100 langkah.
- Early stopping patience: 3.
- Max sequence length: 256.
- Weight decay: 0,01; warmup ratio: 0,10.
- Full determinism diaktifkan.

GB-PLST tetap menggunakan pseudo-`O` masking, GOLD–pseudo balancing, tanpa confidence weighting, dan tanpa class weighting. GOLD diulang delapan kali sehingga 1.920 kalimat GOLD efektif diseimbangkan dengan 1.901 kalimat pseudo.

## Metrik dan analisis

Metrik primer adalah strict entity-level micro-F1 pada test. Metrik sekunder meliputi macro-F1, precision, recall, F1 PER/LOC/ORG/MISC, dan token accuracy. ROC-AUC token-level hanya menjadi diagnostik tambahan.

Analisis menggunakan pasangan seed yang sama dan melaporkan:

- mean, standard deviation, dan 95% t confidence interval;
- perbedaan GB-PLST dikurangi GOLD-only untuk setiap seed;
- paired t-test, exact Wilcoxon, dan exact sign-flip test;
- Cohen's dz dan paired bootstrap 95% CI;
- win/tie/loss;
- pooled confusion matrix sebagai diagnostik agregat.

Dengan lima seed, p-value harus dibaca bersama ukuran efek, interval, dan konsistensi arah. Hasil tidak signifikan tidak boleh disebut bukti ekuivalensi.

## Kebijakan locked test

Hash test wajib `f48cd94be42cf465934e197906ecc1a7bd0cc2b54f09f0e6b6638944c1aba344`. Setelah `TEST_OPENING_RECORD.json` dibuat, dilarang mengubah metode, hyperparameter, seed, data, aturan seleksi, atau mengecualikan run berdasarkan hasil test. Semua hasil harus dilaporkan, termasuk hasil negatif.

Setelah agregasi Fase 8H selesai, eksperimen inti dinyatakan tertutup. Analisis tambahan hanya boleh bersifat diagnostik atau menjadi studi baru yang tidak mengubah klaim konfirmatori Fase 8H.
