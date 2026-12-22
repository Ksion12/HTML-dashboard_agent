import pandas as pd
import numpy as np
import re
import warnings
from difflib import SequenceMatcher

warnings.filterwarnings("ignore")

# ============================================================
# Константы
# ============================================================

DATE_NAME_HINTS = [
    'date', 'дата', 'time', 'время', 'month', 'месяц', 'year', 'год',
    'day', 'день', 'hour', 'час', 'min', 'timestamp', 'dt', 'period', 'период'
]

INVALID_STRINGS = {
    'nan', 'none', '', ' ', '-', '.', 'invalid', 'n/a', 'na',
    'null', '?', '??',
}

NUMBER_WORDS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    'hundred': 100,
}

GENDER_ALIASES = {
    'f': 'female', 'fem': 'female', 'female': 'female',
    'woman': 'female', 'girl': 'female',
    'm': 'male', 'male': 'male', 'man': 'male', 'boy': 'male',
    'mail': 'male', 'mael': 'male',
}

CATEGORY_ALIASES = {
    'cloth': 'clothing', 'clothng': 'clothing', 'clothes': 'clothing',
    'clothin': 'clothing', 'clothing': 'clothing',
    'electronic': 'electronics', 'electornic': 'electronics',
    'electornics': 'electronics', 'elecronics': 'electronics',
    'electronics': 'electronics',
    'grocery': 'grocery', 'grocey': 'grocery', 'groceries': 'grocery',
    'grocerys': 'grocery', 'grocerie': 'grocery',
    'furniture': 'furniture', 'furnitre': 'furniture', 'furnitur': 'furniture',
    'home decor': 'home decor', 'homedecor': 'home decor',
    'home-decor': 'home decor', 'homedeco': 'home decor',
}

PAYMENT_ALIASES = {
    'cash': 'cash',
    'credit card': 'credit card', 'creditcard': 'credit card',
    'credit': 'credit card',
    'debit card': 'debit card', 'debitcard': 'debit card',
    'debit': 'debit card',
    'upi': 'upi', 'paytm': 'paytm',
    'netbanking': 'netbanking', 'net banking': 'netbanking',
    'online': 'online',
}

# Порядок важен: более специфичные роли идут раньше
COLUMN_ROLES = {
    'gender':   ['gender', 'sex', 'пол'],
    'payment':  ['payment', 'pay', 'оплат'],
    'name':     ['name', 'имя', 'фио'],
    'age':      ['age', 'возраст'],
    'quantity': ['quantity', 'qty', 'кол'],
    'price':    ['price', 'цен'],
    'total':    ['total', 'сумм', 'итог'],
    'category': ['category', 'катег', 'type', 'тип'],
}

NAME_QUALIFIERS = {
    'customer', 'user', 'client', 'person', 'first', 'last', 'full',
    'фио', 'имя', 'фамил', 'клиент', 'сотрудник',
}


# ============================================================
# Хелперы
# ============================================================

def _tokens(s):
    """Разбивает имя колонки на токены (snake_case, camelCase, русский)."""
    s = re.sub(r'([a-zа-я])([A-ZА-Я])', r'\1_\2', str(s))
    return re.findall(r'[a-zа-я0-9]+', s.lower())


def _get_role(col_name):
    """Определяет роль колонки по имени: gender/category/payment/name/age/..."""
    tokens = _tokens(col_name)
    for role, kws in COLUMN_ROLES.items():
        for kw in kws:
            for tok in tokens:
                if kw == 'пол':
                    matched = (tok == 'пол')
                else:
                    matched = tok.startswith(kw)
                if not matched:
                    continue
                if role == 'name':
                    if any(q in tokens for q in NAME_QUALIFIERS):
                        return 'name'
                    # имя без квалификатора — не наша роль, идём дальше
                    continue
                return role
    return None


def _is_date_name(col_name) -> bool:
    cn = str(col_name).lower()
    return any(h in cn for h in DATE_NAME_HINTS)


def _ratio(a, b) -> float:
    return SequenceMatcher(None, str(a), str(b)).ratio()


def _norm_text(v):
    """strip + lower + схлопывание пробелов + мусор → NaN."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    s = re.sub(r'[\r\n\t]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    if s in INVALID_STRINGS:
        return np.nan
    return s


def _parse_number(v):
    """Число из float/int/строки/слова-числа."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().lower()
    if s in INVALID_STRINGS:
        return np.nan
    if s in NUMBER_WORDS:
        return float(NUMBER_WORDS[s])
    s = s.replace(',', '.')
    s = re.sub(r'[^\d.\-]', '', s)
    if s in ('', '-', '.'):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_dates(series: pd.Series) -> pd.Series:
    """Парсинг дат: mixed + перебор популярных форматов + fallback."""
    s = series.astype(str).str.strip()
    s = s.replace(list(INVALID_STRINGS), np.nan)

    try:
        r = pd.to_datetime(s, errors='coerce', format='mixed', dayfirst=True)
        if r.notna().mean() > 0.5:
            return r
    except Exception:
        pass

    formats = (
        '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d',
        '%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y',
        '%m-%d-%Y', '%m/%d/%Y', '%m.%d.%Y',
        '%d-%b-%Y', '%d %b %Y', '%b-%d-%Y',
    )
    for fmt in formats:
        for variant in (s, s.str.title()):
            try:
                r = pd.to_datetime(variant, errors='coerce', format=fmt)
                if r.notna().mean() > 0.5:
                    return r
            except Exception:
                pass

    return pd.to_datetime(s, errors='coerce', dayfirst=True)


def _fix_gender(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in INVALID_STRINGS:
        return np.nan
    if s in GENDER_ALIASES:
        return GENDER_ALIASES[s]
    if s.startswith('fem'):
        return 'female'
    if s.startswith('mal'):
        return 'male'
    return s


def _fix_category_series(s: pd.Series) -> pd.Series:
    """Применяет словарь алиасов + fuzzy к каноническим значениям."""
    canonical = set(CATEGORY_ALIASES.values())

    def first(x):
        if pd.isna(x):
            return np.nan
        v = str(x).strip().lower()
        if v in INVALID_STRINGS:
            return np.nan
        if v in CATEGORY_ALIASES:
            return CATEGORY_ALIASES[v]
        best, br = None, 0.0
        for c in canonical:
            r = _ratio(v, c)
            if r > br:
                br, best = r, c
        if br >= 0.8:
            return best
        return v

    s = s.apply(first)

    # Вторичный fuzzy: неизвестные опечатки → к частым значениям в самой колонке
    counts = s.dropna().value_counts()
    if len(counts) < 2:
        return s

    values = counts.index.tolist()
    canon_map = {}
    for i in range(len(values)):
        v = values[i]
        for j in range(i):
            w = canon_map.get(values[j], values[j])
            if _ratio(v, w) >= 0.8 and counts[v] <= counts[w] * 0.7:
                canon_map[v] = w
                break
    if canon_map:
        s = s.replace(canon_map)
    return s


def _fix_payment(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in INVALID_STRINGS:
        return np.nan
    if s in PAYMENT_ALIASES:
        return PAYMENT_ALIASES[s]
    candidates = ['credit card', 'debit card', 'netbanking', 'online',
                  'cash', 'upi', 'paytm']
    best, br = None, 0.0
    for c in candidates:
        r = _ratio(s, c)
        if r > br:
            br, best = r, c
    return best if br >= 0.8 else s


def _fix_name(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    if s.lower() in INVALID_STRINGS:
        return np.nan
    s = s.replace('@', 'a')
    s = re.sub(r'[^\w\s\-]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    if not s:
        return np.nan
    return s.title()


# ============================================================
# Главная функция
# ============================================================

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Полная очистка данных. Возвращает чистый DataFrame.

    Что делается:
    1. Нормализация текста (strip, lower, схлопывание пробелов, мусор → NaN).
    2. Роль-специфичные фиксы: gender, category, payment, name.
    3. Конвертация чисел из текста (включая слова-числа one/two/thirty).
    4. Парсинг дат в разных форматах (включая invalid → NaT).
    5. Отрицательные значения в age/quantity/price/total → NaN.
    6. Возраст > 120 → NaN.
    7. Total: если Quantity × Price совпадает с Total в большинстве строк —
       пустые Total досчитываются, несоответствующие — пересчитываются.
    8. Производные days_* между датами.
    9. Удаление дубликатов и полностью пустых строк.
   10. IQR-winsorization числовых колонок (только если выбросов ≤ 5%).
    """
    df = df.copy()

    # ---------- 1. Нормализация текста ----------
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].apply(_norm_text)

    # ---------- 2. Роль-специфичные фиксы ----------
    for col in list(df.columns):
        role = _get_role(col)
        if role == 'gender':
            df[col] = df[col].apply(_fix_gender)
        elif role == 'category':
            df[col] = _fix_category_series(df[col])
        elif role == 'payment':
            df[col] = df[col].apply(_fix_payment)
        elif role == 'name':
            df[col] = df[col].apply(_fix_name)

    # ---------- 3. Числа из текста ----------
    for col in list(df.columns):
        if df[col].dtype != 'object':
            continue
        if _is_date_name(col):
            continue
        role = _get_role(col)
        if role in ('gender', 'category', 'payment', 'name'):
            continue

        converted = df[col].apply(_parse_number)
        if converted.notna().sum() > max(1, len(converted) * 0.5):
            df[col] = converted

    # ---------- 4. Даты ----------
    for col in list(df.columns):
        name_hint = _is_date_name(col)

        # Excel-серийные номера и числовые годы
        if pd.api.types.is_numeric_dtype(df[col]) and name_hint:
            s = df[col].dropna()
            if not s.empty:
                if s.between(20000, 60000).mean() > 0.7:
                    df[col] = pd.to_datetime(
                        df[col], unit='D', origin='1899-12-30', errors='coerce'
                    )
                    continue
                if s.between(1900, 2100).mean() > 0.7:
                    try:
                        df[col] = pd.to_datetime(
                            df[col].astype('Int64').astype(str),
                            format='%Y', errors='coerce'
                        )
                        continue
                    except Exception:
                        pass

        if df[col].dtype == 'object':
            sample = df[col].dropna().astype(str).head(100)
            if sample.empty:
                continue
            has_sep = sample.str.contains(r'[-./]').any()
            has_digit = sample.str.contains(r'\d').any()
            if name_hint or (has_sep and has_digit):
                parsed = _parse_dates(df[col])
                if parsed.notna().mean() > 0.5:
                    df[col] = parsed

    # ---------- 5. Отрицательные значения → NaN ----------
    for col in list(df.columns):
        role = _get_role(col)
        if role in ('age', 'quantity', 'price', 'total') and pd.api.types.is_numeric_dtype(df[col]):
            df.loc[df[col] < 0, col] = np.nan

    # ---------- 6. Возраст > 120 → NaN ----------
    for col in list(df.columns):
        if _get_role(col) == 'age' and pd.api.types.is_numeric_dtype(df[col]):
            df.loc[df[col] > 120, col] = np.nan

    # ---------- 7. Согласованность Total = Quantity × Price ----------
    total_col = next((c for c in df.columns if _get_role(c) == 'total'), None)
    qty_col = next((c for c in df.columns if _get_role(c) == 'quantity'), None)
    price_col = next((c for c in df.columns if _get_role(c) == 'price'), None)

    if total_col and qty_col and price_col:
        types_ok = (
            pd.api.types.is_numeric_dtype(df[total_col]) and
            pd.api.types.is_numeric_dtype(df[qty_col]) and
            pd.api.types.is_numeric_dtype(df[price_col])
        )
        if types_ok:
            expected = df[qty_col] * df[price_col]
            both = df[total_col].notna() & expected.notna()

            # Пересчитываем только если в большинстве строк формула верна
            if both.sum() >= 3:
                matches = ((df[total_col] - expected).abs() <= 0.01) & both
                if matches.sum() / both.sum() >= 0.7:
                    # пустые Total досчитываем
                    mask_missing = df[total_col].isna() & expected.notna()
                    df.loc[mask_missing, total_col] = expected[mask_missing]

                    # несоответствующие — пересчитываем
                    mask_bad = both & ((df[total_col] - expected).abs() > 0.01)
                    df.loc[mask_bad, total_col] = expected[mask_bad]

    # ---------- 8. Производные days_* между датами ----------
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if len(date_cols) >= 2:
        for i in range(len(date_cols)):
            for j in range(i + 1, len(date_cols)):
                c1, c2 = date_cols[i], date_cols[j]
                df[f'days_{c1}_to_{c2}'] = (df[c2] - df[c1]).dt.days

    # ---------- 9. Дубликаты и пустые строки ----------
    df.drop_duplicates(inplace=True)
    df.dropna(how='all', inplace=True)

    # ---------- 10. IQR-winsorization ----------
    for col in df.select_dtypes(include=[np.number]).columns:
        cn = str(col).lower()
        if 'id' in cn or cn.startswith('days_'):
            continue

        s = df[col].dropna()
        if s.empty:
            continue

        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue

        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out_frac = ((s < lo) | (s > hi)).mean()
        if out_frac <= 0.05:           # если выбросов мало — обрезаем
            df[col] = df[col].clip(lower=lo, upper=hi)

    return df
