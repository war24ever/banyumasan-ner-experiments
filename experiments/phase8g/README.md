# NER Banyumasan — Fase 8G Multi-Seed GB-PLST

Fase 8G adalah eksperimen inti untuk menguji kestabilan **Gold-Balanced Partial-Label Self-Training (GB-PLST)**. Seluruh kondisi dilatih ulang melalui unified loss implementation yang sama.

## Desain

Empat kondisi:

1. `gold_only` — kontrol supervised.
2. `primary_hard` — GOLD + hard pseudo-label termasuk pseudo-`O`.
3. `primary_masked_o` — pseudo-`O` diabaikan dari loss, tanpa balancing.
4. `gb_plst` — pseudo-`O` masking dan GOLD–pseudo balancing sekitar 1:1.

Lima seed berpasangan: `13, 21, 42, 87, 100`. Total 20 run.

Semua run menggunakan XLM-R base, learning rate `2e-5`, effective batch size 16, max length 256, maksimum 600 optimization steps, evaluasi setiap 100 steps, dan early stopping patience 3. Validation sama dan locked test tetap tidak digunakan.

## Menjalankan

1. Ekstrak ZIP dan unggah notebook `notebooks/NER_Banyumasan_08G_MultiSeed_GBPLST_Colab.ipynb` ke Colab.
2. Aktifkan GPU dan jalankan sel 1–5.
3. Sel 6 secara default menjalankan satu run dan menyimpannya ke Drive.
4. Jalankan lagi sel 6 untuk run berikutnya. Run yang selesai dilewati.
5. Bila runtime terputus, ulangi sel 1–5 lalu sel 6; checkpoint run aktif dilanjutkan.
6. Setelah 20/20, jalankan agregasi dan unduh ZIP hasil.

Hasil permanen: `MyDrive/NER_Banyumasan/phase8g_multiseed_gbplst_v1`.

## Keluaran statistik

- semua hasil run dan riwayat evaluasi;
- mean, SD, dan 95% t confidence interval;
- paired t-test dan exact Wilcoxon;
- Holm-adjusted p-values;
- Cohen's dz;
- paired bootstrap 95% CI untuk selisih micro-F1;
- jumlah win/tie/loss pada seed berpasangan;
- pooled confusion matrix;
- grafik micro-F1 per seed, mean CI, dan mean F1 per kelas.

Metrik primer adalah strict entity-level micro-F1. Macro-F1 dan F1 PER/LOC/ORG/MISC menjadi metrik sekunder penting. ROC-AUC token-level tidak menggantikan strict F1.
