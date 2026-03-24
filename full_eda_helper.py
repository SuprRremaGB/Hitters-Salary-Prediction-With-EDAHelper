#!/usr/bin/env python
# coding: utf-8

# # Full EDA Helper Notebook
# 
# Bu notebook, **EDAHelper** sınıfı ile kapsamlı bir Keşifsel Veri Analizi (EDA) akışı sağlar.
# 
# **İçerdiği Başlıca Özellikler:**
# - Veri yükleme (`from_csv`)
# - Genel özet (şekil, dtypes, head/tail, info)
# - Eksik değer analizi
# - Sayısal / kategorik değişken özetleri
# - Histogram ve boxplot çizimleri
# - Korelasyon matrisi ve ısı haritası
# - Outlier tespiti (IQR yöntemi) ve temizleme
# - Tüm sayısal değişkenler için otomatik outlier raporu
# - Eksik değer doldurma (mean / median / mode / ffill / bfill)
# - Özellik ölçekleme (MinMaxScaler, StandardScaler)
# - PCA ile 2B projeksiyon ve görselleştirme
# - Otomatik PDF EDA raporu üretimi (`generate_pdf_report`)
# 

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from matplotlib.backends.backend_pdf import PdfPages
import re


get_ipython().run_line_magic('matplotlib', 'inline')


# ## EDAHelper Sınıfı

# In[ ]:


class EDAHelper:
    """Kapsamlı EDA işlemleri için yardımcı sınıf."""

    def __init__(self, df: pd.DataFrame):
        # Orijinal df'yi bozmamak için kopya tutalım
        self.df = df.copy()

    # -------------------------------------------------
    # Alternatif kurucu: CSV'den yükleme
    # -------------------------------------------------
    @classmethod
    def from_csv(cls, path, sep=',', parse_dates=None, encoding='utf-8'):
        df = pd.read_csv(path, sep=sep, parse_dates=parse_dates, encoding=encoding)
        return cls(df)

    # -------------------------------------------------
    # 1) Genel Özet
    # -------------------------------------------------
    def quick_overview(self, head_n: int = 5, tail_n: int = 5):
        df = self.df
        print('--- Şekil (satır, sütun) ---')
        print(df.shape)
        print('\n--- Sütun tipleri ---')
        print(df.dtypes)
        print('\n--- İlk satırlar ---')
        display(df.head(head_n))
        print('\n--- Son satırlar ---')
        display(df.tail(tail_n))
        print('\n--- Bilgi (info) ---')
        df.info(memory_usage='deep')

    # -------------------------------------------------
    # 2) Eksik Değer Analizi
    # -------------------------------------------------
    def missing_values_report(self) -> pd.DataFrame:
        df = self.df
        n_rows = len(df)
        missing_count = df.isnull().sum()
        missing_ratio = (missing_count / n_rows) * 100
        report = pd.DataFrame({
            'missing_count': missing_count,
            'missing_ratio_%': missing_ratio
        }).sort_values('missing_count', ascending=False)
        print('Eksik değer raporu:')
        display(report)
        return report

    # -------------------------------------------------
    # 3) Sayısal / Kategorik Özetler
    # -------------------------------------------------
    def numeric_summary(self) -> pd.DataFrame:
        num_df = self.df.select_dtypes(include=[np.number])
        summary = num_df.describe().T
        print('Sayısal değişken özeti:')
        display(summary)
        return summary

    def categorical_summary(self, max_unique: int = 20):
        df = self.df
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            print(f"\nSütun: {col}")
            print('Benzersiz değer sayısı:', df[col].nunique(dropna=False))
            if df[col].nunique(dropna=False) <= max_unique:
                display(df[col].value_counts(dropna=False).to_frame('count'))
            else:
                print('Çok fazla kategori olduğu için ayrıntılı tablo gösterilmedi.')

    # -------------------------------------------------
    # 4) Histogram & Boxplot
    # -------------------------------------------------
    def plot_histograms(self, cols=None, bins: int = 30):
        df = self.df
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in cols:
            plt.figure()
            df[col].dropna().hist(bins=bins)
            plt.title(f'Dağılım - {col}')
            plt.xlabel(col)
            plt.ylabel('Frekans')
            plt.tight_layout()
            plt.show()

    def plot_boxplots(self, cols=None):
        df = self.df
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in cols:
            plt.figure()
            df[[col]].boxplot()
            plt.title(f'Boxplot - {col}')
            plt.tight_layout()
            plt.show()

    # -------------------------------------------------
    # 5) Korelasyon Matrisi ve Isı Haritası
    # -------------------------------------------------
    def plot_correlation_heatmap(self, method: str = 'pearson', round_decimals: int = 2) -> pd.DataFrame:
        num_df = self.df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            print('Korelasyon için en az iki sayısal sütun gerekli.')
            return pd.DataFrame()
        corr = num_df.corr(method=method)
        print('Korelasyon matrisi:')
        display(corr.round(round_decimals))

        plt.figure(figsize=(8, 6))
        plt.imshow(corr.values, interpolation='nearest')
        plt.title('Korelasyon Isı Haritası')
        plt.colorbar()
        ticks = np.arange(len(corr.columns))
        plt.xticks(ticks, corr.columns, rotation=90)
        plt.yticks(ticks, corr.columns)
        plt.tight_layout()
        plt.show()
        return corr

    # -------------------------------------------------
    # 6) Outlier Tespiti (IQR) ve Toplu Rapor
    # -------------------------------------------------
    def _iqr_bounds(self, series: pd.Series):
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return lower, upper

    def get_missing_samples(self, col: str) -> pd.DataFrame:
      """Return rows where the specified column has missing (NaN) values."""
      if col not in self.df.columns:
          raise ValueError(f'{col} sütunu DataFrame içinde bulunamadı.')

      missing_df = self.df[self.df[col].isna()]
      print(f"Missing sample count ({col}): {len(missing_df)}")
      return missing_df

    def fill_missing_from_column(self, target_col: str, source_col: str) -> pd.DataFrame:

      if target_col not in self.df.columns:
          raise ValueError(f"{target_col} column not found.")
      if source_col not in self.df.columns:
          raise ValueError(f"{source_col} column not found.")

    # Rows where target_col is missing
      missing_mask = self.df[target_col].isna()

      fixed_rows = []

      for idx, row in self.df[missing_mask].iterrows():
          text = str(row[source_col])

        # search for any 4-digit number (e.g., 1999, 2004, 2017)
          found = re.search(r'\b(19|20)\d{2}\b', text)

          if found:
              year = int(found.group(0))
              self.df.at[idx, target_col] = year
              fixed_rows.append(idx)

      print(f"Fixed {len(fixed_rows)} missing values using '{source_col}'.")

      return self.df.loc[fixed_rows]

    def detect_outliers_iqr(self, col: str) -> pd.DataFrame:
        if col not in self.df.columns:
            raise ValueError(f'{col} sütunu DataFrame içinde bulunamadı.')
        if not np.issubdtype(self.df[col].dtype, np.number):
            raise TypeError('Outlier tespiti için sütun sayısal olmalıdır.')
        lower, upper = self._iqr_bounds(self.df[col])
        outliers = self.df[(self.df[col] < lower) | (self.df[col] > upper)]
        print(f"Outlier sayısı ({col}): {len(outliers)}")
        return outliers

    def remove_outliers_iqr(self, col: str):
        if col not in self.df.columns:
            raise ValueError(f'{col} sütunu DataFrame içinde bulunamadı.')
        if not np.issubdtype(self.df[col].dtype, np.number):
            raise TypeError('Outlier temizleme için sütun sayısal olmalıdır.')
        lower, upper = self._iqr_bounds(self.df[col])
        before = len(self.df)
        self.df = self.df[(self.df[col] >= lower) & (self.df[col] <= upper)]
        after = len(self.df)
        print(f"Temizlendi: {before - after} satır silindi ({col}).")

    def outlier_report_all(self) -> pd.DataFrame:
        num_df = self.df.select_dtypes(include=[np.number])
        records = []
        for col in num_df.columns:
            lower, upper = self._iqr_bounds(num_df[col])
            mask = (num_df[col] < lower) | (num_df[col] > upper)
            count = mask.sum()
            ratio = (count / len(num_df)) * 100
            records.append({
                'column': col,
                'outlier_count': count,
                'outlier_ratio_%': ratio,
                'lower_bound': lower,
                'upper_bound': upper
            })
        report = pd.DataFrame(records).sort_values('outlier_ratio_%', ascending=False)
        print('Tüm sayısal sütunlar için outlier raporu:')
        display(report)
        return report

    # -------------------------------------------------
    # 7) Eksik Değer Doldurma
    # -------------------------------------------------
    def fill_missing(self, strategy: str = 'mean', cols=None):
        """Eksik değerleri doldur.

        strategy: 'mean', 'median', 'mode', 'ffill', 'bfill'
        cols: None ise tüm sütunlar üzerinde çalışır.
        """
        df = self.df
        if cols is None:
            cols = df.columns

        for col in cols:
            if strategy in ['mean', 'median'] and not np.issubdtype(df[col].dtype, np.number):
                # sayısal olmayanlarda mean/median anlamsız
                continue
            if strategy == 'mean':
                value = df[col].mean()
                df[col].fillna(value, inplace=True)
            elif strategy == 'median':
                value = df[col].median()
                df[col].fillna(value, inplace=True)
            elif strategy == 'mode':
                if df[col].mode().empty:
                    continue
                value = df[col].mode()[0]
                df[col].fillna(value, inplace=True)
            elif strategy == 'ffill':
                df[col].fillna(method='ffill', inplace=True)
            elif strategy == 'bfill':
                df[col].fillna(method='bfill', inplace=True)
            else:
                raise ValueError('Geçersiz strategy. mean/median/mode/ffill/bfill kullanın.')

        self.df = df
        print(f"Eksik değer doldurma tamamlandı. Strateji: {strategy}")

    # -------------------------------------------------
    # 8) Özellik Ölçekleme (MinMax & Standard)
    # -------------------------------------------------
    def scale_minmax(self, cols=None, feature_range=(0, 1)) -> MinMaxScaler:
        df = self.df
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        scaler = MinMaxScaler(feature_range=feature_range)
        df[cols] = scaler.fit_transform(df[cols])
        self.df = df
        print('MinMaxScaler uygulandı. Ölçeklenen sütunlar:', cols)
        return scaler

    def scale_standard(self, cols=None) -> StandardScaler:
        df = self.df
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
        self.df = df
        print('StandardScaler uygulandı. Ölçeklenen sütunlar:', cols)
        return scaler

    # -------------------------------------------------
    # 9) Basit Encoding (Label / One-Hot)
    # -------------------------------------------------
    def label_encode(self, col: str) -> LabelEncoder:
        if col not in self.df.columns:
            raise ValueError(f'{col} sütunu DataFrame içinde bulunamadı.')
        le = LabelEncoder()
        self.df[col] = le.fit_transform(self.df[col].astype(str))
        print(f"Label Encoding uygulandı: {col}")
        return le

    def one_hot_encode(self, col: str) -> pd.DataFrame:
        if col not in self.df.columns:
            raise ValueError(f'{col} sütunu DataFrame içinde bulunamadı.')
        dummies = pd.get_dummies(self.df[col], prefix=col)
        self.df = pd.concat([self.df.drop(columns=[col]), dummies], axis=1)
        print(f"One-Hot Encoding uygulandı: {col}")
        return dummies

    # -------------------------------------------------
    # 10) PCA Görselleştirme
    # -------------------------------------------------
    def pca_plot(self, n_components: int = 2, cols=None, standardize: bool = True):
        df = self.df
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(cols) < n_components:
            raise ValueError('Seçilen sütun sayısı PCA bileşen sayısından az.')

        X = df[cols].dropna()
        if standardize:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = X.values

        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)

        if n_components >= 2:
            plt.figure(figsize=(6, 5))
            plt.scatter(X_pca[:, 0], X_pca[:, 1])
            plt.xlabel('PC1')
            plt.ylabel('PC2')
            plt.title('PCA (ilk iki bileşen)')
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(6, 3))
            plt.scatter(np.arange(len(X_pca[:, 0])), X_pca[:, 0])
            plt.xlabel('Örnek index')
            plt.ylabel('PC1')
            plt.title('PCA - Tek Bileşen')
            plt.tight_layout()
            plt.show()

        print('Açıklanan varyans oranları:', pca.explained_variance_ratio_)
        return pca

    # -------------------------------------------------
    # 11) Otomatik PDF EDA Raporu
    # -------------------------------------------------
    def generate_pdf_report(self, filename: str = 'eda_report.pdf'):
        df = self.df
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        with PdfPages(filename) as pdf:
            # Sayfa 1: Genel bilgiler
            fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4 boyutuna yakın
            ax.axis('off')
            text_lines = []
            text_lines.append('EDA Raporu')
            text_lines.append('')
            text_lines.append(f'Satır sayısı: {df.shape[0]}')
            text_lines.append(f'Sütun sayısı: {df.shape[1]}')
            text_lines.append('')
            text_lines.append('Sütun tipleri:')
            for col, dtype in df.dtypes.items():
                text_lines.append(f'  - {col}: {dtype}')
            text = '\n'.join(text_lines)
            ax.text(0.01, 0.99, text, va='top', ha='left')
            pdf.savefig(fig)
            plt.close(fig)

            # Sayfa 2: Eksik değer özeti
            mis_report = self.missing_values_report()
            fig, ax = plt.subplots(figsize=(8.27, 11.69))
            ax.axis('off')
            ax.table(cellText=mis_report.round(2).values,
                     colLabels=mis_report.columns,
                     rowLabels=mis_report.index,
                     loc='center')
            ax.set_title('Eksik Değer Raporu')
            pdf.savefig(fig)
            plt.close(fig)

            # Histogram sayfaları
            for col in num_cols:
                fig, ax = plt.subplots(figsize=(8, 4))
                df[col].dropna().hist(bins=30, ax=ax)
                ax.set_title(f'Histogram - {col}')
                ax.set_xlabel(col)
                ax.set_ylabel('Frekans')
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            # Korelasyon ısı haritası
            if len(num_cols) >= 2:
                corr = df[num_cols].corr()
                fig, ax = plt.subplots(figsize=(8, 6))
                cax = ax.imshow(corr.values, interpolation='nearest')
                fig.colorbar(cax)
                ax.set_xticks(np.arange(len(num_cols)))
                ax.set_xticklabels(num_cols, rotation=90)
                ax.set_yticks(np.arange(len(num_cols)))
                ax.set_yticklabels(num_cols)
                ax.set_title('Korelasyon Isı Haritası')
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        print(f'PDF rapor oluşturuldu: {filename}')


# ## Örnek Kullanım
# 
# Aşağıdaki örneklerde, EDAHelper sınıfını nasıl kullanabileceğinizi görebilirsiniz.
# Sadece kendi veri dosyanızın yolunu ve sütun isimlerini uyarlamanız yeterli.
# 

# In[ ]:


# Örnek kullanım (yorum satırlarını kaldırıp düzenleyerek kullanın)
# helper = EDAHelper.from_csv('veri.csv')
# helper.quick_overview()
# helper.missing_values_report()
# helper.numeric_summary()
# helper.categorical_summary()
# helper.outlier_report_all()
# helper.get_missing_samples('xx')
# helper.fill_missing_from_column('Year','Name')
# helper.detect_outliers_iqr('bir_sayisal_sutun')
# helper.remove_outliers_iqr('bir_sayisal_sutun')
# helper.fill_missing(strategy='mean')
# helper.scale_standard()
# helper.label_encode('kategorik_sutun')
# helper.one_hot_encode('baska_kategorik_sutun')
# helper.pca_plot(n_components=2)
# helper.generate_pdf_report('eda_raporum.pdf')

