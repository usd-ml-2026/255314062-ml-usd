{
  "cells": [
    {
      "cell_type": "markdown",
      "id": "a4f37287",
      "metadata": {
        "id": "a4f37287"
      },
      "source": [
        "# PERTEMUAN 8 — PRAKTIKUM PEMBELAJARAN MESIN\n",
        "## **Bagaimana EDA dan preprocessing menentukan pilihan Hierarchical Clustering atau K-Means?**\n",
        "\n",
        "**DAIS32W · 150 menit praktikum · Praktikum individual **\n",
        "\n",
        "> **Tujuan:** Mahasiswa dapat: (a) membuktikan keterkaitan materi Pertemuan 1–7 dengan struktur clustering; (b) mengaudit apakah jarak dan model layak diuji; (c) membandingkan Ward dan K-Means dengan data, fitur dan k yang sebanding; (d) melakukan ablation dan mempertanggungjawabkan keputusan tanpa label; serta (e) menyusun portofolio satu notebook dengan tabel eksperimen dan profil cluster..\n",
        "\n",
        "**Sebelum mulai**\n",
        "\n",
        "1. Buka notebook di Jupyter/Google Colab/Kaggle; gunakan *Python 3* dengan `numpy`, `pandas`, `matplotlib`, `scipy`, dan `scikit-learn`.\n",
        "2. Jalankan cell berurutan dari atas ke bawah. Tulis jawaban di setiap kotak **✍️ JAWABAN ANDA** (ubah sel Markdown dengan *double click*).\n",
        "3. **Jangan mengubah label cultivar Wine menjadi fitur**, atau menggunakannya untuk memilih model. Cluster tidak mempunyai label benar untuk pelatihan.\n",
        "4. Setiap tabel/grafik perlu diinterpretasikan. Tidak cukup hanya screenshot atau menulis “skor meningkat”.\n",
        "5. **Pilih algoritma berdasarkan dua jenis bukti:** kelayakan awal dari EDA, dan hasil perbandingan yang menggunakan representasi/evaluasi setara. Hasilnya boleh berbeda dari contoh dosen bila ada penjelasan yang benar.\n",
        "\n",
        "**Identitas:** NIM: `ISI_NIM` · Nama: `ISI_NAMA` · Tanggal: `ISI_TANGGAL`."
      ]
    },
    {
      "cell_type": "markdown",
      "id": "f4033b37",
      "metadata": {
        "id": "f4033b37"
      },
      "source": [
        "### Peta hubungan teori P1–P7 dengan praktikum P8\n",
        "\n",
        "| Materi terdahulu | Apa yang diuji dalam praktikum ini? | Bukti yang harus muncul |\n",
        "|:--|:--|:--|\n",
        "| **P1 — Problem framing & tipe belajar** | Kapan mencari kelompok tanpa label? Apa tujuan analisis? | Rumusan tujuan + unit analisis |\n",
        "| **P2 — Vektor, matriks, jarak, objektif** | Jarak Euclidean, centroid/inertia, Ward ΔSSE | Cocokkan contoh enam Wine dari teori |\n",
        "| **P3 — Desain eksperimen & generalisasi** | Perbandingan adil, satu perubahan per run, tidak memilih atas label tersembunyi | Tabel ablation + keterbatasan |\n",
        "| **P4 — EDA & kualitas data** | Tipe fitur, sebaran, missing, duplikasi, outlier, korelasi | Issue log berdasar angka |\n",
        "| **P5 — Cleaning & preprocessing** | Imputasi, scaling, penanganan nilai ekstrem, dampak transformasi | Hasil raw vs StandardScaler dan data terganggu |\n",
        "| **P6 — Feature selection & PCA** | Redundansi, korelasi, kehilangan informasi | Perbandingan full vs selection vs PCA |\n",
        "| **P7 — UTS integrasi** | Audit keputusan, eksperimen tercatat, keterulangan | FINAL_DECISION + README GitHub |\n",
        "\n",
        "*Catatan*: Split training/validation/test tidak otomatis diwajibkan untuk **eksplorasi unsupervised deskriptif** atas satu kumpulan data. Jika metode akan diterapkan atau diklaim menggeneralisasi ke data baru, preprocessing serta evaluasi keluar-sampel harus dirancang secara terpisah. Jangan mengira bahwa cluster selalu memiliki ground truth."
      ]
    },
    {
      "cell_type": "markdown",
      "id": "c841e0ad",
      "metadata": {
        "id": "c841e0ad"
      },
      "source": [
        "## P0 — Memulai tanpa mengubah konfigurasi algoritma\n",
        "**JALANKAN:** cell import, versi pustaka, dan seed. Notebook memakai dataset bawaan scikit-learn; **tidak memerlukan internet maupun CSV eksternal**. Jika `ModuleNotFoundError`, instal library pada environment Jupyter/Colab yang sesuai, lalu mulai ulang kernel."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "60958e0e",
      "metadata": {
        "id": "60958e0e"
      },
      "outputs": [],
      "source": [
        "import sys, warnings, time\n",
        "from pathlib import Path\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "from scipy.cluster.hierarchy import linkage, dendrogram\n",
        "from scipy.spatial.distance import pdist, squareform\n",
        "from sklearn.datasets import load_wine, make_blobs, make_moons\n",
        "from sklearn.cluster import AgglomerativeClustering, KMeans\n",
        "from sklearn.preprocessing import StandardScaler, RobustScaler\n",
        "from sklearn.impute import SimpleImputer\n",
        "from sklearn.decomposition import PCA\n",
        "from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score\n",
        "import sklearn, scipy\n",
        "from IPython.display import display\n",
        "\n",
        "SEED = 2026\n",
        "rng = np.random.default_rng(SEED)\n",
        "OUTDIR = Path('P08_output')\n",
        "OUTDIR.mkdir(exist_ok=True)\n",
        "pd.set_option('display.max_columns', 15)\n",
        "print('Python:', sys.version.split()[0], '| scikit-learn:', sklearn.__version__, '| SciPy:', scipy.__version__)\n",
        "print('Random seed:', SEED, '| Output:', OUTDIR.resolve())"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "4681382a",
      "metadata": {
        "id": "4681382a"
      },
      "source": [
        "## P1 — Dari hitungan teori ke Python\n",
        "**SUMBER NYATA:** `sklearn.datasets.load_wine()` (178 sampel, 13 fitur numerik). Pengelompokan **tidak memakai** `wine.target`. Contoh dari teori memilih indeks `[0,2,59,60,175,176]` dan dua fitur (`alcohol`, `color_intensity`).\n",
        "\n",
        "**JALANKAN:** tampilkan enam observasi, jarak A–B, dan dua skenario kelompok S1/S2. Cocokkan dengan Bagian 6 materi teori."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "ee69e48c",
      "metadata": {
        "id": "ee69e48c"
      },
      "outputs": [],
      "source": [
        "wine = load_wine(as_frame=True)\n",
        "X_raw = wine.data.copy()   # HANYA fitur kimia; label cultivar wine.target tidak masuk\n",
        "X_raw.index.name = 'row_id'\n",
        "contoh_id = [0, 2, 59, 60, 175, 176]\n",
        "contoh = X_raw.loc[contoh_id, ['alcohol', 'color_intensity']].copy()\n",
        "contoh.index = list('ABCDEF')\n",
        "print('Dataset:', X_raw.shape, '| Target tersedia untuk sumber, tetapi TIDAK dimasukkan ke clustering.')\n",
        "display(contoh)\n",
        "dist = squareform(pdist(contoh.to_numpy(), metric='euclidean'))\n",
        "print('Jarak A-B =', round(dist[0,1],4), '(teori ≈ 1.0707)')\n",
        "S1 = [0,0,1,1,2,2]   # A,B | C,D | E,F\n",
        "S2 = [0,1,0,1,2,2]   # A,C | B,D | E,F\n",
        "print('Silhouette S1 =', round(silhouette_score(contoh, S1),4), '(teori ≈ 0.686)')\n",
        "print('Silhouette S2 =', round(silhouette_score(contoh, S2),4), '(teori ≈ 0.098)')\n",
        "assert X_raw.shape == (178, 13)"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "2288a240",
      "metadata": {
        "id": "2288a240"
      },
      "source": [
        "**✍️ JAWABAN ANDA — P1.** Apa arti label `S1`/`S2`? Mengapa rata-rata silhouette dapat berbeda meski nilai keenam observasi sama? Jelaskan apakah hasil enam baris sudah bisa menjadi kesimpulan untuk seluruh Wine Dataset.\n",
        "\n",
        "**Jawab di sini:** `...`"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "4ade9d88",
      "metadata": {
        "id": "4ade9d88"
      },
      "source": [
        "## P2 — EDA sebelum clustering: apakah metode berbasis jarak masuk akal?\n",
        "\n",
        "> **Pertanyaan keputusan:** dataset berukuran berapa, fitur apa yang tersedia, adakah kualitas data bermasalah, apakah skala timpang, apakah banyak fitur redundan, dan apakah perlu mengeksplorasi hierarki?\n",
        "\n",
        "### P2-A. Profil data dan audit missing/duplikasi\n",
        "**JALANKAN:** lihat `head`, ukuran, tipe data, missing, duplikasi, rentang, dan sebaran. **Jangan langsung scaling / clustering**."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "580bc19b",
      "metadata": {
        "id": "580bc19b"
      },
      "outputs": [],
      "source": [
        "display(X_raw.head(5))\n",
        "report_eda = pd.DataFrame({\n",
        "    'dtype':X_raw.dtypes.astype(str),\n",
        "    'missing':X_raw.isna().sum(),\n",
        "    'mean':X_raw.mean(),\n",
        "    'std':X_raw.std(ddof=0),\n",
        "    'min':X_raw.min(),\n",
        "    'median':X_raw.median(),\n",
        "    'max':X_raw.max(),\n",
        "})\n",
        "report_eda['range'] = report_eda['max'] - report_eda['min']\n",
        "print('Ukuran n,p:', X_raw.shape)\n",
        "print('Total missing:', int(X_raw.isna().sum().sum()))\n",
        "print('Duplikat persis:', int(X_raw.duplicated().sum()))\n",
        "print('Fitur konstan:', list(X_raw.columns[X_raw.nunique() <= 1]))\n",
        "print('Rasio rentang terbesar/terkecil =', round(report_eda['range'].max()/report_eda['range'].min(),2))\n",
        "display(report_eda.round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "f008e91e",
      "metadata": {
        "id": "f008e91e"
      },
      "source": [
        "### P2-B. Distribusi, outlier, dan seberapa timpang skala fitur?\n",
        "**JALANKAN:** tinjau histogram beberapa fitur dan jumlah nilai di luar batas IQR (indikasi statistik, bukan otomatis kesalahan). Tingginya skala `proline` perlu dibandingkan dengan fitur berskala kecil."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "8097823d",
      "metadata": {
        "id": "8097823d"
      },
      "outputs": [],
      "source": [
        "selected = ['alcohol', 'color_intensity', 'proline']\n",
        "fig, axes = plt.subplots(1,3, figsize=(12,3.2))\n",
        "for ax,col in zip(axes, selected):\n",
        "    ax.hist(X_raw[col], bins=18, edgecolor='white')\n",
        "    ax.set_title(f'Distribusi {col}'); ax.set_xlabel(col); ax.set_ylabel('Jumlah sampel')\n",
        "plt.tight_layout(); plt.show()\n",
        "q1, q3 = X_raw.quantile(.25), X_raw.quantile(.75)\n",
        "iqr = q3-q1\n",
        "outlier_iqr = ((X_raw.lt(q1-1.5*iqr)) | (X_raw.gt(q3+1.5*iqr))).sum()\n",
        "print('Jumlah observasi di luar batas 1.5×IQR per fitur (tidak otomatis dihapus):')\n",
        "display(outlier_iqr.sort_values(ascending=False).rename('jumlah_outlier').to_frame().head(8))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "fbe6de1e",
      "metadata": {
        "id": "fbe6de1e"
      },
      "source": [
        "### P2-C. Korelasi, kedekatan, dan tampilan dua dimensi\n",
        "**JALANKAN:** perhatikan korelasi absolut tertinggi, lalu bandingkan histogram jarak pasangan pada data mentah vs distandardisasi. Angka jarak antarrepresentasi **tidak dapat dibandingkan sebagai jarak bersatuan sama**. Scatter 2D hanyalah proyeksi dua fitur, bukan gambaran lengkap 13 dimensi."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "782ac421",
      "metadata": {
        "id": "782ac421"
      },
      "outputs": [],
      "source": [
        "corr = X_raw.corr(numeric_only=True)\n",
        "upper = corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))\n",
        "flat = upper.stack().sort_values(ascending=False)\n",
        "print('Pasangan korelasi absolut terbesar:')\n",
        "display(flat.head(6).rename('abs(Pearson r)').to_frame())\n",
        "fig, axes=plt.subplots(1,2,figsize=(11,4))\n",
        "im=axes[0].imshow(corr, vmin=-1,vmax=1,cmap='coolwarm')\n",
        "axes[0].set_xticks(range(13), labels=X_raw.columns, rotation=90, fontsize=7)\n",
        "axes[0].set_yticks(range(13), labels=X_raw.columns, fontsize=7)\n",
        "axes[0].set_title('Korelasi Pearson antar fitur')\n",
        "plt.colorbar(im,ax=axes[0],fraction=.047)\n",
        "axes[1].scatter(X_raw['alcohol'],X_raw['color_intensity'],alpha=.68,s=19)\n",
        "axes[1].set_title('Dua fitur asli, bukan 13D lengkap')\n",
        "axes[1].set_xlabel('alcohol'); axes[1].set_ylabel('color_intensity')\n",
        "plt.tight_layout();plt.show()\n",
        "X_std = StandardScaler().fit_transform(X_raw)\n",
        "draw, dstd = pdist(X_raw.to_numpy()), pdist(X_std)\n",
        "fig,axes=plt.subplots(1,2,figsize=(10,3.1))\n",
        "axes[0].hist(draw,bins=45);axes[0].set_title('Pairwise distance: fitur mentah')\n",
        "axes[1].hist(dstd,bins=45);axes[1].set_title('Pairwise distance: setelah StandardScaler')\n",
        "for ax in axes: ax.set_xlabel('Jarak Euclidean');ax.set_ylabel('Pasangan')\n",
        "plt.tight_layout();plt.show()\n",
        "print('Median pairwise raw:',round(float(np.median(draw)),3),'| standardized:',round(float(np.median(dstd)),3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "a1b45d37",
      "metadata": {
        "id": "a1b45d37"
      },
      "source": [
        "### P2-D. **WAJIB: issue log sebelum model pertama**\n",
        "Isi **minimal lima temuan numerik**. Contoh yang benar: “Jumlah missing = ..., sehingga imputasi pada dataset asli [perlu/tidak perlu]”. Temuan dapat menyatakan tidak ditemukan masalah; jangan menciptakan masalah yang tidak ada.\n",
        "\n",
        "| Temuan/isu data | Bukti angka/tabel dari output | Risiko untuk jarak/cluster | Keputusan sementara |\n",
        "|---|---|---|---|\n",
        "| 1. n, p, tipe fitur | ... | ... | ... |\n",
        "| 2. Missing & duplikasi | ... | ... | ... |\n",
        "| 3. Rentang & skala | ... | ... | ... |\n",
        "| 4. Outlier berdasarkan IQR | ... | ... | ... |\n",
        "| 5. Korelasi/redundansi | ... | ... | ... |\n",
        "\n",
        "**✍️ PERTANYAAN KELAYAKAN.** (1) Mengapa dendrogram mungkin berguna untuk 178 sampel? (2) Apakah skala fitur dapat membelokkan jarak? (3) Apakah data harus dipaksa menjadi cluster kompak? (4) Kapan centroid K-Means lebih bermanfaat daripada riwayat merge?\n",
        "\n",
        "**Kesimpulan EDA sementara (sebelum model):** `...`"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "3a2ac629",
      "metadata": {
        "id": "3a2ac629"
      },
      "source": [
        "## P3 — Bandingkan algoritma dengan kondisi yang **sama**\n",
        "\n",
        "**Aturan eksperimen adil:** Ward dan K-Means dibandingkan pada **X dan k yang sama**. Baseline pertama memakai `StandardScaler`, Euclidean, `k=2–5`; K-Means `n_init=20`, `random_state=2026`. `silhouette` lebih tinggi biasanya lebih baik; `DBI` lebih kecil biasanya lebih baik, tetapi keduanya tidak membuktikan makna domain.\n",
        "\n",
        "**Konstruk kode evaluasi** (jalankan, tidak perlu mengubah kecuali diminta): `evaluate_run()` menyimpan identitas run, model, representasi, k, skor pada **ruang evaluasi standar X_std yang sama**, skor pada ruang training, DBI, ukuran cluster terkecil, dan waktu fit. Score pada ruang training berbeda hanya bersifat deskriptif, **bukan dasar membandingkan raw dengan PCA**."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "67e1b1bd",
      "metadata": {
        "id": "67e1b1bd"
      },
      "outputs": [],
      "source": [
        "EXPERIMENTS = []\n",
        "ALL_LABELS = {}\n",
        "\n",
        "def evaluate_run(run_id, X_fit, method='Ward', k=3, X_eval=None, notes=''):\n",
        "    X_fit = np.asarray(X_fit, dtype=float)\n",
        "    X_eval = X_fit if X_eval is None else np.asarray(X_eval, dtype=float)\n",
        "    assert len(X_fit)==len(X_eval), 'Jumlah baris ruang fit dan evaluasi harus sama.'\n",
        "    t0 = time.perf_counter()\n",
        "    if method == 'Ward':\n",
        "        est = AgglomerativeClustering(n_clusters=k, linkage='ward')\n",
        "    elif method == 'K-Means':\n",
        "        est = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=SEED)\n",
        "    else: raise ValueError('Pilih Ward atau K-Means')\n",
        "    labs = est.fit_predict(X_fit)\n",
        "    elapsed = time.perf_counter()-t0\n",
        "    sizes = np.bincount(labs)\n",
        "    sil_eval = silhouette_score(X_eval,labs) if 1<len(sizes)<len(labs) else np.nan\n",
        "    dbi_eval = davies_bouldin_score(X_eval,labs) if 1<len(sizes)<len(labs) else np.nan\n",
        "    sil_fit = silhouette_score(X_fit,labs) if 1<len(sizes)<len(labs) else np.nan\n",
        "    # SSE/within-cluster sum of squares, dihitung untuk KEDUA metode di X_eval yang sama.\n",
        "    # Hanya layak dibandingkan untuk n, k, dan ruang evaluasi yang sama.\n",
        "    sse = sum(((X_eval[labs==j]-X_eval[labs==j].mean(axis=0))**2).sum()\n",
        "              for j in np.unique(labs))\n",
        "    row = {'run':run_id,'model':method,'k':k,'n':len(labs),'fit_dim':X_fit.shape[1],\n",
        "           'silhouette_common':sil_eval,'DBI_common':dbi_eval, 'SSE_common':sse,\n",
        "           'silhouette_fit_space':sil_fit,\n",
        "           'min_size':int(sizes.min()),'max_size':int(sizes.max()),\n",
        "           'size_pattern':str(sorted(sizes.tolist())), 'fit_seconds':elapsed,'catatan':notes}\n",
        "    EXPERIMENTS.append(row)\n",
        "    ALL_LABELS[run_id]=labs\n",
        "    return row\n",
        "\n",
        "print('Fungsi perbandingan siap. Nama metrik utama: silhouette_common dan DBI_common.')"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "1cb10a38",
      "metadata": {
        "id": "1cb10a38"
      },
      "source": [
        "### P3-A. Baseline B1: Ward vs K-Means, data dan k sama\n",
        "**JALANKAN:** 8 run (2 algoritma × k=2,3,4,5) pada Wine standar. **JAWAB:** apakah silhouette, DBI, dan ukuran cluster menunjuk metode yang sama? Apakah Ward punya manfaat non-numerik (dendrogram)?"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "a72268fa",
      "metadata": {
        "id": "a72268fa"
      },
      "outputs": [],
      "source": [
        "for k in [2,3,4,5]:\n",
        "    for method in ['Ward','K-Means']:\n",
        "        evaluate_run(f'B1_{method.replace(\"-\",\"\")}_k{k}',X_std,method,k,X_eval=X_std,notes='Wine standardized, 13 fitur')\n",
        "baseline_table=pd.DataFrame(EXPERIMENTS)\n",
        "display(baseline_table[['run','model','k','silhouette_common','DBI_common','min_size','max_size']].round(3))\n",
        "fig,ax=plt.subplots(figsize=(8.2,3.7))\n",
        "for method,sub in baseline_table.groupby('model'):\n",
        "    sub=sub.sort_values('k');ax.plot(sub.k,sub.silhouette_common,marker='o',label=method)\n",
        "ax.set(title='Wine 13 fitur: silhouette pada ruang StandardScaler yang sama',xlabel='Jumlah cluster (k)',ylabel='Silhouette')\n",
        "ax.legend();ax.grid(alpha=.2);plt.tight_layout();plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "716bec75",
      "metadata": {
        "id": "716bec75"
      },
      "source": [
        "### P3-B. Dendrogram: kapan Hierarchical punya nilai tambah?\n",
        "**JALANKAN:** dendrogram Wine standardized. Untuk keterbacaan, grafik menggunakan `truncate_mode='lastp'`; **semua 178 sampel tetap dipakai** untuk membentuk linkage. Cabang pada tampilan terpotong adalah agregasi, bukan observasi asli."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "ab6b36df",
      "metadata": {
        "id": "ab6b36df"
      },
      "outputs": [],
      "source": [
        "Z_ward = linkage(X_std, method='ward', metric='euclidean')\n",
        "fig,ax=plt.subplots(figsize=(11,4))\n",
        "dendrogram(Z_ward,truncate_mode='lastp',p=20,show_leaf_counts=True,ax=ax)\n",
        "ax.set(title='Dendrogram Ward — Wine standardized (20 node akhir ditampilkan)',xlabel='Daun/cabang gabungan',ylabel='Tinggi linkage Ward')\n",
        "plt.tight_layout();plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "f17a1957",
      "metadata": {
        "id": "f17a1957"
      },
      "source": [
        "**✍️ JAWABAN ANDA — P3 (minimal 100 kata).** Pilih satu k yang menurut Anda layak (bukan otomatis yang skor maksimum). Sebutkan **dua angka** pendukung dan **satu alasan kegunaan dendrogram/centroid**. Jelaskan apakah hasil audit P2 sudah cukup untuk memastikan algoritma terbaik.\n",
        "\n",
        "**Jawab di sini:** `...`"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "1acc8eee",
      "metadata": {
        "id": "1acc8eee"
      },
      "source": [
        "## P4 — Ablation: uji pengaruh materi preprocessing dan feature engineering P1–P7\n",
        "\n",
        "**Aturan satu-perubahan:** bandingkan satu keputusan yang diubah, dengan metode dan k tetap. Gunakan `k=3` sebagai titik awal **untuk belajar mekanisme**, bukan klaim jumlah cluster optimal.\n",
        "\n",
        "Untuk membandingkan representasi berbeda, seluruh partisi dievaluasi pada `X_std` yang sama (`silhouette_common`, `DBI_common`). Dengan ini, kita menilai apakah partisi tetap masuk akal dalam ruang 13 fitur standar. Tampilkan juga skor ruang fit untuk mempelajari sensitivitas metrik."
      ]
    },
    {
      "cell_type": "markdown",
      "id": "f9a225a2",
      "metadata": {
        "id": "f9a225a2"
      },
      "source": [
        "### P4-A. Ablation scaling: raw vs standard vs robust, Ward dan K-Means\n",
        "**JALANKAN:** dataset sama; yang berubah hanya cara scaling. Jelaskan mengapa silhouette di ruang mentah bisa tinggi meskipun fitur berunit besar mendominasi."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "30a6d36d",
      "metadata": {
        "id": "30a6d36d"
      },
      "outputs": [],
      "source": [
        "X_robust = RobustScaler().fit_transform(X_raw)\n",
        "for method in ['Ward','K-Means']:\n",
        "    for tag,Xv in [('RAW',X_raw.to_numpy()),('STD',X_std),('ROBUST',X_robust)]:\n",
        "        evaluate_run(f'P4_{method.replace(\"-\",\"\")}_{tag}', Xv, method, 3, X_eval=X_std,\n",
        "                     notes=f'pengaruh scaling: {tag}')\n",
        "rows_scaling = pd.DataFrame(EXPERIMENTS).query(\"run.str.startswith('P4_')\",engine='python')\n",
        "display(rows_scaling[['run','silhouette_common','silhouette_fit_space','DBI_common','min_size']].round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "0355634e",
      "metadata": {
        "id": "0355634e"
      },
      "source": [
        "### P4-B. Ablation *feature selection*: menghapus fitur sangat berkorelasi\n",
        "**JALANKAN:** fitur diseleksi dengan filter korelasi absolut `>0.80`; angka ambang dipilih sebagai contoh, **bukan aturan universal**. Dalam clustering, fitur dengan korelasi tinggi bisa tetap punya arti domain; selalu catat fitur yang dibuang."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "eea97c1c",
      "metadata": {
        "id": "eea97c1c"
      },
      "outputs": [],
      "source": [
        "THRESHOLD_R = 0.80\n",
        "corr_abs = X_raw.corr().abs()\n",
        "upper_only = corr_abs.where(np.triu(np.ones(corr_abs.shape),k=1).astype(bool))\n",
        "to_drop = [c for c in upper_only.columns if (upper_only[c] > THRESHOLD_R).any()]\n",
        "cols_keep = [c for c in X_raw.columns if c not in to_drop]\n",
        "X_select = StandardScaler().fit_transform(X_raw[cols_keep])\n",
        "print('Fitur dibuang:', to_drop, '| jumlah tersisa:', len(cols_keep), 'dari 13')\n",
        "for method in ['Ward','K-Means']:\n",
        "    evaluate_run(f'P4_{method.replace(\"-\",\"\")}_SELECT', X_select,method,3,X_eval=X_std,notes='Corr filter > .80')"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "eb3c6d1d",
      "metadata": {
        "id": "eb3c6d1d"
      },
      "source": [
        "### P4-C. Ablation PCA 90% explained variance\n",
        "**JALANKAN:** standardisasi dilanjutkan PCA; cek berapa komponen yang diperlukan untuk mencapai minimal 90% variance. PCA adalah transformasi gabungan fitur, bukan pemilihan kolom asli; skor ruang PCA tidak sepenuhnya sebanding dengan skor ruang standar, maka gunakan *common evaluation space*."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "76c16bbe",
      "metadata": {
        "id": "76c16bbe"
      },
      "outputs": [],
      "source": [
        "pca = PCA(n_components=0.90, svd_solver='full')\n",
        "X_pca = pca.fit_transform(X_std)\n",
        "print('PCA: dimensi', X_std.shape[1], '→', X_pca.shape[1],\n",
        "      '| retained cumulative EVR:',round(float(pca.explained_variance_ratio_.sum()),4))\n",
        "for method in ['Ward','K-Means']:\n",
        "    evaluate_run(f'P4_{method.replace(\"-\",\"\")}_PCA90', X_pca, method,3,X_eval=X_std,notes='StandardScaler + PCA 90%')\n",
        "fig,ax=plt.subplots(figsize=(6,2.9))\n",
        "ax.plot(range(1,X_pca.shape[1]+1),np.cumsum(pca.explained_variance_ratio_),marker='o')\n",
        "ax.axhline(.90,ls='--',label='Target EVR 90%')\n",
        "ax.set(title='PCA: informasi variance yang dipertahankan',xlabel='Jumlah komponen',ylabel='Cumulative explained variance')\n",
        "ax.set_ylim(0,1.03);ax.legend();plt.tight_layout();plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "ea2bb953",
      "metadata": {
        "id": "ea2bb953"
      },
      "source": [
        "### P4-D. Ablation nilai ekstrem: clip berbasis IQR (analisis sensitivitas)\n",
        "**JALANKAN:** membatasi nilai di luar 1,5×IQR sebagai **eksperimen sensitivitas**, bukan keputusan otomatis bahwa nilai ekstrem salah. Jangan mengklaim setiap perubahan skor adalah perbaikan yang sah tanpa alasan domain."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "97289208",
      "metadata": {
        "id": "97289208"
      },
      "outputs": [],
      "source": [
        "low, high = q1-1.5*iqr, q3+1.5*iqr\n",
        "X_clip = X_raw.clip(lower=low,upper=high,axis='columns')\n",
        "changed_cells = int((X_clip != X_raw).sum().sum())\n",
        "X_clip_std=StandardScaler().fit_transform(X_clip)\n",
        "print('Nilai sel yang berubah akibat IQR clipping:',changed_cells)\n",
        "for method in ['Ward','K-Means']:\n",
        "    evaluate_run(f'P4_{method.replace(\"-\",\"\")}_CLIP', X_clip_std,method,3,X_eval=X_std,notes='IQR clip pada fitur asli')"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "76a97f28",
      "metadata": {
        "id": "76a97f28"
      },
      "source": [
        "### P4-E. Tabel percobaan terkendali\n",
        "**JALANKAN:** bandingkan **B1 k=3** dengan P4 scaling, selection, PCA, dan clipping. **JAWAB:** fitur/dimensi apa yang berubah? Apakah nilai *common* dan *fit* bergerak searah? Mengapa “skor lebih tinggi” tidak otomatis berarti metode lebih baik?"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "862d56dd",
      "metadata": {
        "id": "862d56dd"
      },
      "outputs": [],
      "source": [
        "all_results = pd.DataFrame(EXPERIMENTS)\n",
        "compare_p4=all_results[(all_results.k.eq(3)) & ((all_results.run.str.startswith('B1_')) | (all_results.run.str.startswith('P4_')))]\n",
        "display(compare_p4[['run','model','fit_dim','silhouette_common','DBI_common',\n",
        "                    'silhouette_fit_space','min_size','size_pattern']].round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "d0e8f01b",
      "metadata": {
        "id": "d0e8f01b"
      },
      "source": [
        "**✍️ JAWABAN ANDA — P4.** Isi **minimal tiga** pasangan ablation dan satu kalimat sebab-akibat yang masuk akal. Klaim “PCA memperbaiki model karena skor naik” belum cukup; jelaskan pengurangan dimensi dan risiko hilangnya informasi.\n",
        "\n",
        "| Dua run dibandingkan | Hanya keputusan apa yang berubah? | Perubahan metrik (angka) | Penjelasan + trade-off |\n",
        "|---|---|---|---|\n",
        "| ... | ... | ... | ... |\n",
        "| ... | ... | ... | ... |\n",
        "| ... | ... | ... | ... |\n",
        "\n",
        "**Jawab di sini:** `...`"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "a6e27c67",
      "metadata": {
        "id": "a6e27c67"
      },
      "source": [
        "## P5 — Bukti dari P4–P5: apa akibat **missing, duplikasi, dan outlier**?\n",
        "\n",
        "Wine asli tidak memiliki missing/duplikasi persis. Karena itu kita membentuk **SALINAN TERGANGGU secara sengaja**. Baris asli tidak diubah; simulasi ini **bukan karakteristik Wine asli**. Tujuannya menunjukkan prosedur cleaning dan kualitas data memengaruhi hasil clustering.\n",
        "\n",
        "**Keputusan penting:** model clustering memerlukan matriks numerik tanpa NaN. Nilai yang hilang harus ditangani; duplikasi dapat mengubah bobot pola; outlier dapat menggeser centroid atau mengubah urutan merge. Jangan menilai preprocessing yang dipilih berdasarkan label asli Wine."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "c9013f35",
      "metadata": {
        "id": "c9013f35"
      },
      "outputs": [],
      "source": [
        "X_dirty = X_raw.copy()\n",
        "# Sengaja menaruh missing pada beberapa sel, menduplikasi beberapa baris,\n",
        "# dan membuat 1 nilai proline ekstrem; semua ini simulasi pembelajaran.\n",
        "missing_rng = np.random.default_rng(SEED+11)\n",
        "missing_pairs = missing_rng.choice(len(X_dirty)*3, size=20, replace=False)\n",
        "for idx in missing_pairs:\n",
        "    r, cidx = divmod(int(idx), 3)\n",
        "    X_dirty.iloc[r, cidx] = np.nan\n",
        "outlier_row=17\n",
        "original_proline=float(X_dirty.iloc[outlier_row][\"proline\"])\n",
        "X_dirty.loc[outlier_row, 'proline'] = original_proline*8\n",
        "X_dirty=pd.concat([X_dirty, X_dirty.loc[[0,2,59,60]]],ignore_index=True)\n",
        "print('Wine ASLI:',X_raw.shape, 'missing',int(X_raw.isna().sum().sum()),'duplikat',int(X_raw.duplicated().sum()))\n",
        "print('Wine SALINAN TERGANGGU:',X_dirty.shape,'missing',int(X_dirty.isna().sum().sum()),\n",
        "      'duplikat',int(X_dirty.duplicated().sum()))\n",
        "print('Outlier buatan: proline row 17 sebelum',original_proline,'sesudah',original_proline*8)"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "926e54dd",
      "metadata": {
        "id": "926e54dd"
      },
      "source": [
        "### P5-A. Bandingkan dua penanganan: naive vs audit + cleaning\n",
        "**PENTING:** `naive` memakai imputasi mean dan tetap membiarkan duplikasi serta outlier buatan. `cleaned` memakai median, menghapus duplikasi persis sebelum fit scaler, lalu clipping ringan dari kuantil 1%–99% sebagai **contoh kebijakan simulasi**, bukan aturan baku. Karena penghapusan duplikasi mengubah n, metrik antar-output tidak apple-to-apple. Untuk **bukti perbandingan adil**, model fit pada versi yang sudah dibersihkan lalu **diproyeksikan kembali pada 178 baris bersih asli** tidak trivial untuk Ward yang tidak punya `predict`. Karena itu bagian ini fokus pada perubahan hasil, jumlah anggota, dan audit kualitas; **jangan membandingkan angka antar-n secara langsung untuk menyatakan menang**."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "e789f58d",
      "metadata": {
        "id": "e789f58d"
      },
      "outputs": [],
      "source": [
        "X_dirty_naive=SimpleImputer(strategy='mean').fit_transform(X_dirty)\n",
        "X_dirty_naive_std=StandardScaler().fit_transform(X_dirty_naive)\n",
        "X_dirty_dedup=X_dirty.drop_duplicates().copy()\n",
        "X_dirty_median=pd.DataFrame(SimpleImputer(strategy='median').fit_transform(X_dirty_dedup),columns=X_raw.columns)\n",
        "ql=X_dirty_median.quantile(.01); qh=X_dirty_median.quantile(.99)\n",
        "X_dirty_clean=X_dirty_median.clip(lower=ql,upper=qh,axis='columns')\n",
        "X_dirty_clean_std=StandardScaler().fit_transform(X_dirty_clean)\n",
        "for tag,Xv in [('DIRTY_MEAN_NO_CLEAN',X_dirty_naive_std),('CLEAN_MEDIAN_CLIP',X_dirty_clean_std)]:\n",
        "    for method in ['Ward','K-Means']:\n",
        "        evaluate_run(f'P5_{method.replace(\"-\",\"\")}_{tag}',Xv,method,3,X_eval=Xv,\n",
        "                     notes='DATA SIMULASI TERGANGGU; n bisa berubah')\n",
        "P5_table=pd.DataFrame(EXPERIMENTS)\n",
        "display(P5_table[P5_table.run.str.startswith('P5_')][['run','n','silhouette_fit_space','DBI_common','min_size','max_size']].round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "c038b2c4",
      "metadata": {
        "id": "c038b2c4"
      },
      "source": [
        "### P5-B. **Ablation yang lebih adil:** satu masalah data dalam satu waktu, jumlah baris tetap 178\n",
        "\n",
        "**JALANKAN:** supaya perubahan bisa diatribusikan lebih jelas, buat tiga dataset dengan baris sama: (i) **original**, (ii) **missing 20 sel lalu median imputation**, (iii) **satu outlier buatan pada `proline`**. Bandingkan partisi pada `X_std` asli yang **sama**. Ini mengisolasi dampak yang lebih spesifik daripada P5-A."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "8b51034a",
      "metadata": {
        "id": "8b51034a"
      },
      "outputs": [],
      "source": [
        "X_miss_only=X_raw.copy()\n",
        "for idx in missing_pairs:\n",
        "    r,cidx=divmod(int(idx),3)\n",
        "    X_miss_only.iloc[r,cidx]=np.nan\n",
        "X_miss_imp=SimpleImputer(strategy='median').fit_transform(X_miss_only)\n",
        "X_miss_std=StandardScaler().fit_transform(X_miss_imp)\n",
        "X_outlier_only=X_raw.copy()\n",
        "X_outlier_only.loc[outlier_row,'proline']=original_proline*8\n",
        "X_outlier_std=StandardScaler().fit_transform(X_outlier_only)\n",
        "for tag,arr in [('ORIGINAL',X_std),('MISSING_MEDIAN',X_miss_std),('OUTLIER_X8',X_outlier_std)]:\n",
        "    for method in ['Ward','K-Means']:\n",
        "        evaluate_run(f'P5_ISOLATED_{method.replace(\"-\",\"\")}_{tag}',arr,method,3,X_eval=X_std,\n",
        "                     notes='n=178, data simulasi, evaluasi X_std original')\n",
        "isolated=pd.DataFrame(EXPERIMENTS)\n",
        "display(isolated[isolated.run.str.startswith('P5_ISOLATED')][['run','n','silhouette_common',\n",
        "           'DBI_common','SSE_common','min_size']].round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "2dd1b220",
      "metadata": {
        "id": "2dd1b220"
      },
      "source": [
        "**✍️ JAWABAN ANDA — P5.** Mengapa missing harus ditangani sebelum Euclidean? Mengapa duplikasi dapat memengaruhi pusat K-Means? Apakah nilai sangat besar pasti salah? Mengapa angka skor dari `n` berbeda **tidak dapat** dipakai membuktikan hasil cleaning lebih baik? Berikan sedikitnya satu bukti angka dari output.\n",
        "\n",
        "**Jawab di sini:** `...`"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "f649c86a",
      "metadata": {
        "id": "f649c86a"
      },
      "source": [
        "## P6 — Dua kondisi data: kapan Ward, kapan K-Means?\n",
        "\n",
        "### Kasus A — Wine asli, 178 × 13, tujuan memahami struktur bertingkat\n",
        "\n",
        "**EDA berkata:** dataset relatif terkelola, fitur numerik, skala sangat berbeda, ada beberapa korelasi tinggi, dan tujuan *eksplorasi hierarki* dapat dibantu dendrogram. Karena itu **Ward layak diuji**. Namun jika yang dicari hanya segmen kompak, K-Means juga layak. Tabel P3 menentukan apakah ada trade-off kualitas numerik dengan nilai dendrogram.\n",
        "\n",
        "### Kasus B — 3.000 titik **SINTETIS**, kelompok kompak, tujuan segmentasi praktis\n",
        "\n",
        "Dataset di bawah **bukan data riil** dan tidak digunakan untuk klaim tentang Wine. Fungsi `make_blobs` hanya menghasilkan dua fitur numerik dan kelompok kompak supaya mudah memahami apakah metode centroid memiliki alasan desain yang kuat. Parameter `centers` diketahui oleh pembuat contoh, tetapi label generator **tidak** dimasukkan ke model.\n",
        "\n",
        "**JALANKAN:** EDA singkat data besar, uji K-Means semua baris, perkirakan pertumbuhan kebutuhan memori matriks jarak. Untuk benchmark adil kualitas K-Means vs Ward, gunakan **subsample yang sama** (`n=450`) dan k yang sama. Keputusan skala besar berlandaskan kebutuhan proses, biaya, dan sifat data—bukan klaim bahwa Ward tidak bisa dijalankan."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "cb1802ec",
      "metadata": {
        "id": "cb1802ec"
      },
      "outputs": [],
      "source": [
        "X_big, _labels_generator_dilarang = make_blobs(\n",
        "    n_samples=3000, centers=[[-5,-4],[1,4],[7,-1]], cluster_std=[1.15,1.2,1.4],\n",
        "    random_state=SEED, n_features=2)\n",
        "# Label generator tidak digunakan untuk fit atau memilih hasil.\n",
        "big = pd.DataFrame(X_big,columns=['fitur_x','fitur_y'])\n",
        "print('EDA data sintetis:',big.shape, 'missing:',big.isna().sum().sum(),\n",
        "      'duplicate:',big.duplicated().sum())\n",
        "display(big.agg(['min','median','std','max']).round(2))\n",
        "fig,ax=plt.subplots(figsize=(6.4,3.5))\n",
        "ax.scatter(big.fitur_x,big.fitur_y,s=4,alpha=.4)\n",
        "ax.set(title='Kasus B: 3.000 titik sintetis tanpa label',xlabel='fitur_x',ylabel='fitur_y');plt.tight_layout();plt.show()\n",
        "for n in [178, 450, 3000, 10000]:\n",
        "    full_mb=(n*n*8)/(1024*1024)\n",
        "    condensed_mb=(n*(n-1)/2*8)/(1024*1024)\n",
        "    print(f'n={n:5d} | n×n float64 kira-kira {full_mb:7.1f} MB | condensed distances {condensed_mb:7.1f} MB')\n",
        "print('Estimasi memori HANYA matriks jarak: bukan total memory atau jaminan alokasi dari library.')"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "45005d33",
      "metadata": {
        "id": "45005d33"
      },
      "outputs": [],
      "source": [
        "X_big_std=StandardScaler().fit_transform(big)\n",
        "# n=450 sama untuk benchmark kualitas (menggunakan random sample index yang pasti)\n",
        "idx_sampel=np.random.default_rng(SEED).choice(len(X_big_std),size=450,replace=False)\n",
        "X_sample=X_big_std[idx_sampel]\n",
        "for method in ['Ward','K-Means']:\n",
        "    evaluate_run(f'P6_SMALL_{method.replace(\"-\",\"\")}',X_sample,method,3,X_eval=X_sample,\n",
        "                 notes='perbandingan n=450 data sintetis dengan ruang/k sama')\n",
        "# n=3000: K-Means dipakai karena tujuan partitioning praktis; bukan mengklaim Ward mustahil\n",
        "large_record=evaluate_run('P6_LARGE_KMeans',X_big_std,'K-Means',3,X_eval=X_big_std,\n",
        "               notes='segmen kompak n=3000, k ditentukan; Ward tidak wajib pada data besar')\n",
        "P6_table=pd.DataFrame(EXPERIMENTS)\n",
        "display(P6_table[P6_table.run.str.startswith('P6_')][['run','n','silhouette_common',\n",
        "          'DBI_common','min_size','fit_seconds']].round(3))"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "88613fa3",
      "metadata": {
        "id": "88613fa3"
      },
      "source": [
        "**✍️ JAWABAN ANDA — P6.** Isilah tabel keputusan berikut dengan **data dari output**, bukan kesimpulan umum tanpa bukti.\n",
        "\n",
        "| Aspek | Kasus A: Wine nyata | Kasus B: data sintetis 3.000 titik |\n",
        "|---|---|---|\n",
        "| Tujuan analisis | ... | ... |\n",
        "| EDA: jumlah & jenis fitur | ... | ... |\n",
        "| Bukti struktur/kepraktisan | ... | ... |\n",
        "| Biaya komputasi & manfaat dendrogram | ... | ... |\n",
        "| Nilai hasil pembanding adil | ... | ... |\n",
        "| **Metode pilihan sementara + alasan** | ... | ... |\n",
        "\n",
        "**Penting:** Pernyataan “K-Means lebih cocok karena dataset lebih besar” **belum memadai**. Tambahkan kebutuhan centroid, tidak memerlukan hierarki, serta trade-off metrik pada kondisi sebanding. Dan jangan menyimpulkan Ward selalu menang untuk data kecil."
      ]
    },
    {
      "cell_type": "markdown",
      "id": "cc05e581",
      "metadata": {
        "id": "cc05e581"
      },
      "source": [
        "### P6-C (opsional) — Ketika keduanya belum tentu cocok\n",
        "**JALANKAN bila waktu cukup:** data bulan sabit sintetis (*make_moons*). Clustering yang hanya mencari kelompok kompak atau menggabungkan berdasarkan Ward mungkin tidak mengikuti bentuk melengkung. Ini pengantar alasan mempelajari **DBSCAN pada Pertemuan 9**. Jangan memaksakan “hierarchical vs K-Means” jika karakter data mengisyaratkan kebutuhan metode lain."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "ac51ba79",
      "metadata": {
        "id": "ac51ba79"
      },
      "outputs": [],
      "source": [
        "X_moon,_ = make_moons(n_samples=350,noise=0.06,random_state=SEED)\n",
        "fig,axes=plt.subplots(1,3,figsize=(11,3.2))\n",
        "axes[0].scatter(X_moon[:,0],X_moon[:,1],s=8);axes[0].set_title('Bentuk data tanpa label')\n",
        "for ax,met in zip(axes[1:],['Ward','K-Means']):\n",
        "    if met=='Ward': labs=AgglomerativeClustering(n_clusters=2,linkage='ward').fit_predict(X_moon)\n",
        "    else: labs=KMeans(n_clusters=2,n_init=20,random_state=SEED).fit_predict(X_moon)\n",
        "    ax.scatter(X_moon[:,0],X_moon[:,1],c=labs,s=8,cmap='coolwarm')\n",
        "    ax.set_title(f'{met}, k=2')\n",
        "for ax in axes: ax.set_xlabel('x');ax.set_ylabel('y')\n",
        "plt.tight_layout();plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "5e135644",
      "metadata": {
        "id": "5e135644"
      },
      "source": [
        "## P7 — Keputusan akhir, interpretasi cluster, dan portofolio\n",
        "\n",
        "### P7-A. Tentukan konfigurasi final berdasarkan **bukti**\n",
        "**WAJIB:** Pilih satu dari Ward/K-Means untuk Wine. Ubah nilai konfigurasi jika beralasan. Anda boleh memilih metode yang tidak paling tinggi silhouette-nya asalkan pilihan bermotivasi, transparan, dan mempertimbangkan kebutuhan pengguna.\n",
        "\n",
        "**EDIT BLOK INI:** pilih kombinasi yang benar-benar Anda ujikan. Opsinya: `scaler = 'StandardScaler' / 'RobustScaler' / 'NONE'`; `representation = 'ALL' / 'CORR' / 'PCA90'`; `clip_iqr = True/False`; model `Ward`/`K-Means`, `k=2–5`. Sel final akan **benar-benar membangun transformasi pilihan Anda**, bukan hanya menuliskan namanya. `PCA90` harus disertai scaling agar variasi tidak dikuasai satuan fitur."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "9259a7e0",
      "metadata": {
        "id": "9259a7e0"
      },
      "outputs": [],
      "source": [
        "FINAL_CONFIG = {\n",
        "    'dataset': 'Wine asli; 178 observasi; 13 fitur numerik; tanpa label',\n",
        "    'scaler':'StandardScaler',  # EDIT: StandardScaler / RobustScaler / NONE\n",
        "    'representation':'ALL',   # EDIT: ALL / CORR / PCA90\n",
        "    'clip_iqr':False,         # EDIT: True atau False\n",
        "    'method':'Ward',          # EDIT: Ward atau K-Means\n",
        "    'k':3,                    # EDIT: 2,3,4,5\n",
        "    'seed': SEED,\n",
        "    'reason':'ISI ALASAN BERDASARKAN BUKTI EDA DAN P3/P4',  # WAJIB EDIT\n",
        "}\n",
        "assert FINAL_CONFIG['method'] in ['Ward','K-Means']\n",
        "assert FINAL_CONFIG['k'] in [2,3,4,5]\n",
        "assert FINAL_CONFIG['scaler'] in ['StandardScaler','RobustScaler','NONE']\n",
        "assert FINAL_CONFIG['representation'] in ['ALL','CORR','PCA90']\n",
        "base_final=X_raw.copy()\n",
        "if FINAL_CONFIG['clip_iqr']:\n",
        "    base_final=base_final.clip(lower=low,upper=high,axis='columns')\n",
        "if FINAL_CONFIG['representation']=='CORR':\n",
        "    base_final=base_final[cols_keep]\n",
        "if FINAL_CONFIG['scaler']=='StandardScaler':\n",
        "    X_final_fit=StandardScaler().fit_transform(base_final)\n",
        "elif FINAL_CONFIG['scaler']=='RobustScaler':\n",
        "    X_final_fit=RobustScaler().fit_transform(base_final)\n",
        "else:\n",
        "    X_final_fit=base_final.to_numpy()\n",
        "if FINAL_CONFIG['representation']=='PCA90':\n",
        "    assert FINAL_CONFIG['scaler']!='NONE', 'PCA90 perlu scaling pada praktikum ini.'\n",
        "    X_final_fit=PCA(n_components=.90,svd_solver='full').fit_transform(X_final_fit)\n",
        "if FINAL_CONFIG['method']=='Ward':\n",
        "    final_labels=AgglomerativeClustering(n_clusters=FINAL_CONFIG['k'],linkage='ward').fit_predict(X_final_fit)\n",
        "else:\n",
        "    final_labels=KMeans(n_clusters=FINAL_CONFIG['k'],n_init=20,random_state=SEED).fit_predict(X_final_fit)\n",
        "print('Final configuration:',FINAL_CONFIG)\n",
        "print('Fitur keluaran transformasi:',X_final_fit.shape[1])\n",
        "print('Silhouette pada ruang fit:',round(silhouette_score(X_final_fit,final_labels),4))\n",
        "print('Silhouette pada ruang evaluasi original standardized:',round(silhouette_score(X_std,final_labels),4))\n",
        "print('DBI common:',round(davies_bouldin_score(X_std,final_labels),4))\n",
        "print('Jumlah anggota:',pd.Series(final_labels).value_counts().sort_index().to_dict())"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "1fa4897b",
      "metadata": {
        "id": "1fa4897b"
      },
      "source": [
        "### P7-B. Profil cluster harus dibaca pada satuan **fitur asli**\n",
        "**JALANKAN:** rata-rata `alcohol`, `color_intensity`, `proline`, dan fitur lain per cluster. Warna atau nomor cluster tidak mempunyai makna kelas. Jangan memberi label normatif “baik/buruk” tanpa domain."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "6ad838f2",
      "metadata": {
        "id": "6ad838f2"
      },
      "outputs": [],
      "source": [
        "profile=X_raw.copy()\n",
        "profile['cluster']=final_labels\n",
        "size_profile=profile.groupby('cluster').size().rename('jumlah')\n",
        "means_profile=profile.groupby('cluster')[['alcohol','color_intensity','proline']].mean()\n",
        "cluster_profile=pd.concat([size_profile,means_profile],axis=1).round(3)\n",
        "display(cluster_profile)\n",
        "fig,ax=plt.subplots(figsize=(6.4,3.7))\n",
        "for c,g in profile.groupby('cluster'):\n",
        "    ax.scatter(g.alcohol,g.color_intensity,alpha=.65,s=22,label=f'Cluster {c} (n={len(g)})')\n",
        "ax.set(title='Profil cluster final pada fitur asli (hanya 2 dari 13 fitur)',xlabel='alcohol',ylabel='color_intensity')\n",
        "ax.legend(fontsize=8);plt.tight_layout();plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "a36f07f1",
      "metadata": {
        "id": "a36f07f1"
      },
      "source": [
        "### P7-C. Export tabel, konfigurasi, dan README untuk portofolio GitHub\n",
        "**JALANKAN:** empat berkas dibuat otomatis pada folder `P08_output`. Setelah itu lengkapi laporan Markdown pada notebook. **README bawaan masih kerangka**, bukan kesimpulan pribadi; wajib diperbaiki sebelum publikasi."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "c7c2ef44",
      "metadata": {
        "id": "c7c2ef44"
      },
      "outputs": [],
      "source": [
        "import json\n",
        "res=pd.DataFrame(EXPERIMENTS)\n",
        "res.to_csv(OUTDIR/'P08_experiment_table.csv',index=False)\n",
        "cluster_profile.to_csv(OUTDIR/'P08_cluster_profile.csv')\n",
        "with open(OUTDIR/'P08_final_config.json','w',encoding='utf-8') as fh:\n",
        "    json.dump(FINAL_CONFIG,fh,ensure_ascii=False,indent=2)\n",
        "readme = f\"\"\"# P08 — Memilih Hierarchical atau K-Means berdasarkan EDA\n",
        "\n",
        "**Dataset utama:** scikit-learn Wine, 178 sampel × 13 fitur numerik. Label target tidak digunakan.\n",
        "\n",
        "## Pertanyaan proyek\n",
        "Bagaimana pilihan scaling, feature selection, PCA, dan konteks pemakaian memengaruhi pemilihan Ward atau K-Means?\n",
        "\n",
        "## Alur eksperimen\n",
        "Audit data → baseline fair comparison → ablation → simulasi kualitas data → keputusan akhir → profil cluster.\n",
        "\n",
        "## Keputusan final (perlu Anda jelaskan kembali dengan angka)\n",
        "- Metode: {FINAL_CONFIG['method']}\n",
        "- k: {FINAL_CONFIG['k']}\n",
        "- Scaling: {FINAL_CONFIG['scaler']}\n",
        "- Representasi: {FINAL_CONFIG['representation']}\n",
        "- Clipping IQR: {FINAL_CONFIG['clip_iqr']}\n",
        "- Silhouette pada ruang StandardScaler: {silhouette_score(X_std,final_labels):.4f}\n",
        "- DBI pada ruang StandardScaler: {davies_bouldin_score(X_std,final_labels):.4f}\n",
        "- Alasan dari mahasiswa: **[GANTI dengan argumen berdasar EDA, perbandingan, risiko]**\n",
        "\n",
        "## Bukti\n",
        "- Notebook utama `.ipynb` (soal, kode, output, interpretasi)\n",
        "- `P08_experiment_table.csv`\n",
        "- `P08_cluster_profile.csv`\n",
        "- `P08_final_config.json`\n",
        "\n",
        "## Keterbatasan\n",
        "[TULISKAN minimal tiga: misalnya sensitivitas skala, pilihan k, interpretasi domain, biaya memori.]\n",
        "\n",
        "## Reproduksi\n",
        "Python 3; NumPy; Pandas; SciPy; scikit-learn; Matplotlib. Jalankan notebook dari atas sampai bawah.\n",
        "\"\"\"\n",
        "(OUTDIR/'README_PORTOFOLIO_P08.md').write_text(readme,encoding='utf-8')\n",
        "print('Berkas dibuat:')\n",
        "for f in sorted(OUTDIR.iterdir()):print('-',f)"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "da9c5671",
      "metadata": {
        "id": "da9c5671"
      },
      "source": [
        "### ✍️ LAPORAN AKHIR — Tulis langsung di notebook (tidak perlu DOCX terpisah)\n",
        "\n",
        "**L1. Rumusan masalah (2–3 kalimat):** Apa objek dan tujuan pengelompokan? Mengapa clustering, bukan classification?\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L2. Ringkasan EDA:** kutip minimal **lima temuan angka** dan satu keputusan preprocessing yang mengikuti temuan tersebut.\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L3. Ablation P1–P7:** sebutkan sedikitnya **tiga eksperimen sah**, perubahan masing-masing, metrik pada ruang evaluasi yang sama, serta pengaruh terhadap interpretasi.\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L4. Mengapa memilih Ward/K-Means untuk Wine?** Sebutkan k dan minimal dua metrik numerik. Jelaskan peran dendrogram atau centroid, biaya komputasi, dan apakah alternatif berbeda mungkin tetap wajar.\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L5. Dua kondisi data:** bandingkan kesimpulan Wine nyata dengan data besar sintetis. Jelaskan mengapa kondisi data dan tujuan aplikasi, bukan sekadar angka silhouette, berpengaruh pada pilihan.\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L6. Analisis keterbatasan & penggunaan bertanggung jawab (min. 3):** misalnya skala, PCA, makna cluster, stabilitas, outlier, keterulangan, pembatasan generalisasi.\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L7. Refleksi profesional (3–5 kalimat):** Apa satu keputusan Anda yang berubah setelah melihat EDA/hasil eksperimen? Bagaimana Anda memverifikasinya?\n",
        "\n",
        "`ISI JAWABAN...`\n",
        "\n",
        "**L8. Tautan portofolio (setelah commit):** `https://github.com/.../commit/...` (pakai URL commit spesifik untuk versi yang dinilai)."
      ]
    },
    {
      "cell_type": "markdown",
      "id": "2c2b6d94",
      "metadata": {
        "id": "2c2b6d94"
      },
      "source": [
        "## CHECKLIST PENGUMPULAN DAN PENILAIAN\n",
        "\n",
        "- [ ] Semua cell berjalan dari atas ke bawah (*Restart & Run All*) tanpa error.\n",
        "- [ ] Setiap bagian P1–P7 dan L1–L8 memiliki jawaban nyata, bukan `ISI...`.\n",
        "- [ ] P2 memuat sedikitnya lima temuan EDA dengan angka.\n",
        "- [ ] P3 membandingkan kedua algoritma pada **data dan k yang sama**.\n",
        "- [ ] P4 menunjukkan sedikitnya tiga ablation yang sah.\n",
        "- [ ] P5 menyebutkan data bermasalah adalah **simulasi**, bukan Wine asli.\n",
        "- [ ] P6 membedakan kebutuhan hierarki vs kepraktisan centroid & biaya pada ukuran berbeda.\n",
        "- [ ] P7 membahas cluster profile pada fitur asli dan batas interpretasi.\n",
        "- [ ] Berkas ekspor tersedia di `P08_output`; notebook dengan output disimpan.\n",
        "- [ ] GitHub: unggah notebook final + README yang sudah ditulis ulang. Jangan unggah data berlisensi/privat tanpa izin.\n",
        "\n"
      ]
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    },
    "colab": {
      "provenance": []
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}