import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

DATE_NAME_HINTS = [
    'date', 'дата', 'time', 'время', 'month', 'месяц', 'year', 'год',
    'day', 'день', 'hour', 'час', 'min', 'timestamp', 'dt', 'period', 'период'
]


def _parse_dates_safe(series: pd.Series) -> pd.Series:
    """Робастный парсинг дат: пробуем mixed-формат, затем популярные форматы."""
    s = series.astype(str).str.strip()
    s = s.replace(['nan', 'None', 'none', '', ' ', '-', '.'], np.nan)

    parsed = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')

    # 1) mixed format (pandas >= 2.0)
    try:
        p = pd.to_datetime(s, errors='coerce', dayfirst=True, format='mixed')
        parsed = parsed.fillna(p)
    except Exception:
        pass

    # 2) популярные форматы
    for fmt in (
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y",
        "%Y/%m/%d", "%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M", "%d.%m.%Y %H:%M:%S"
    ):
        try:
            p = pd.to_datetime(s, errors='coerce', format=fmt, dayfirst=True)
            parsed = parsed.fillna(p)
        except Exception:
            pass

    # 3) общий fallback
    try:
        p = pd.to_datetime(s, errors='coerce', dayfirst=True)
        parsed = parsed.fillna(p)
    except Exception:
        pass

    return parsed


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ==========================================
    # 1. Нормализация текста
    # ==========================================
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str)
        df[col] = df[col].str.lower()
        df[col] = df[col].str.replace(r'[\r\n]+', ' ', regex=True)
        df[col] = df[col].str.replace(r'\s+', ' ', regex=True)
        df[col] = df[col].str.strip()
        df[col] = df[col].replace(['nan', 'none', '', ' ', '.', '-', 'null'], np.nan)

    # ==========================================
    # 2. Числовые колонки из текста
    # ==========================================
    for col in df.columns:
        if df[col].dtype == 'object':
            col_lower = str(col).lower()
            name_hint = any(k in col_lower for k in DATE_NAME_HINTS)
            sample = df[col].dropna().astype(str).head(50)

            # Если колонка похожа на дату — не превращаем её в число
            if name_hint and not sample.empty:
                if sample.str.contains(r'[-./:]').any() or sample.str.match(r'^(19|20)\d{6}$').any():
                    continue

            cleaned = (
                df[col].astype(str)
                .str.replace(' ', '', regex=False)
                .str.replace(',', '.', regex=False)
                .str.replace(r'[^\d.-]', '', regex=True)
            )
            converted = pd.to_numeric(cleaned, errors='coerce')
            if converted.notna().sum() > len(converted) * 0.7:
                df[col] = converted

    # ==========================================
    # 3. Даты
    # ==========================================
    for col in df.columns:
        col_lower = str(col).lower()
        name_hint = any(k in col_lower for k in DATE_NAME_HINTS)

        # 3a. Числовые серийные номера Excel или годы
        if pd.api.types.is_numeric_dtype(df[col]) and name_hint:
            s = df[col]
            if s.between(20000, 60000).mean() > 0.7:
                df[col] = pd.to_datetime(s, unit='D', origin='1899-12-30', errors='coerce')
                continue
            if s.between(1900, 2100).mean() > 0.7:
                try:
                    df[col] = pd.to_datetime(
                        s.astype('Int64').astype(str), format='%Y', errors='coerce'
                    )
                    continue
                except Exception:
                    pass

        # 3b. Текстовые колонки
        if df[col].dtype == 'object':
            sample = df[col].dropna().astype(str).head(100)
            if sample.empty:
                continue
            has_sep = sample.str.contains(r'[-./:]').any()
            has_digit = sample.str.contains(r'\d').any()
            year_like = sample.str.match(r'^(19|20)\d{2}$').any()
            looks_date = name_hint or (has_sep and has_digit) or year_like
            if looks_date:
                parsed = _parse_dates_safe(df[col])
                if parsed.notna().mean() > 0.7:
                    df[col] = parsed

    # ==========================================
    # 4. Производные признаки: разница в днях между датами
    # ==========================================
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if len(date_cols) >= 2:
        for i in range(len(date_cols)):
            for j in range(i + 1, len(date_cols)):
                c1, c2 = date_cols[i], date_cols[j]
                df[f"days_{c1}_to_{c2}"] = (df[c2] - df[c1]).dt.days

    # ==========================================
    # 5. Дубликаты и полностью пустые строки
    # ==========================================
    df.drop_duplicates(inplace=True)
    df.dropna(how='all', inplace=True)

    # ==========================================
    # 6. Выбросы (IQR winsorization)
    # ==========================================
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if 'id' in str(col).lower() or 'days_' in str(col):
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1
        if IQR > 0:
            lo = Q1 - 1.5 * IQR
            hi = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower=lo, upper=hi)

    return df
