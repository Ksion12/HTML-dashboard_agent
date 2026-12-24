import pandas as pd
import numpy as np
import re


DATE_NAME_HINTS = [
    'date', 'дата', 'time', 'время', 'month', 'месяц', 'year', 'год',
    'day', 'день', 'hour', 'час', 'min', 'timestamp', 'dt', 'period', 'период'
]

_NON_ID_WORDS = {
    'valid', 'paid', 'liquid', 'grid', 'void', 'humid',
    'solid', 'rapid', 'hybrid', 'timid', 'stupid', 'splendid',
}

COLUMN_ROLE_HINTS = {
    'gender':   ['gender', 'sex', 'пол'],
    'payment':  ['payment', 'pay', 'оплат', 'способ'],
    'age':      ['age', 'возраст'],
    'quantity': ['quantity', 'qty', 'кол'],
    'price':    ['price', 'цен'],
    'total':    ['total', 'сумм', 'итог'],
    'category': ['category', 'катег', 'product', 'товар', 'тип', 'type'],
    'order_id': ['order', 'заказ'],
}


# ============================================================
# Утилиты
# ============================================================

def _tokens(name):
    s = re.sub(r'([a-zа-я])([A-ZА-Я])', r'\1_\2', str(name))
    return re.findall(r'[a-zа-я0-9]+', s.lower())


def _find_col(df, role):
    """Ищет колонку по роли через токены/подстроки."""
    hints = COLUMN_ROLE_HINTS.get(role, [])
    for h in hints:
        for c in df.columns:
            cn = str(c).lower()
            if h == 'пол':
                if any(t == 'пол' for t in _tokens(c)):
                    return c
            else:
                if h in cn:
                    return c
    return None


def _is_id_col(col) -> bool:
    c = str(col).lower().strip()
    if c in ('id', 'uuid', 'guid', 'инн', 'снилс'):
        return True
    if c.endswith('_id') or c.endswith('-id') or c.endswith('ид'):
        return True
    if c.startswith('id_') or c.startswith('id-'):
        return True
    if c.endswith('id') and c not in _NON_ID_WORDS:
        return True
    if re.search(r'(^|[_\- ])(код|номер)($|[_\- ])', c):
        return True
    return False


def _fmt(x, decimals=2):
    if pd.isna(x):
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    abs_x = abs(x)
    sign = '-' if x < 0 else ''
    if abs_x > 1_000_000_000:
        return f"{sign}{abs_x / 1_000_000_000:.1f}".replace('.', ',') + " млрд."
    if abs_x > 1_000_000:
        return f"{sign}{abs_x / 1_000_000:.1f}".replace('.', ',') + " млн."
    if abs_x > 1_000:
        return f"{sign}{abs_x / 1_000:.1f}".replace('.', ',') + " тыс."
    if abs_x == int(abs_x):
        return f"{sign}{int(abs_x):,}".replace(',', ' ')
    return f"{sign}{abs_x:,.{decimals}f}".replace(',', ' ').replace('.', ',')


def _try_parse_dates(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace(['nan', 'None', 'none', '', ' ', '-', '.'], np.nan)
    try:
        return pd.to_datetime(s, errors='coerce', dayfirst=True, format='mixed')
    except Exception:
        return pd.to_datetime(s, errors='coerce', dayfirst=True)


def _detect_granularities(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return []
    grans = []
    if s.dt.year.nunique() >= 2:
        grans.append(('year', '%Y', 'по годам'))
    if s.dt.strftime('%Y-%m').nunique() >= 2:
        grans.append(('month', '%Y-%m', 'по месяцам'))
    if s.dt.strftime('%Y-%m-%d').nunique() >= 2:
        grans.append(('day', '%Y-%m-%d', 'по дням'))
    has_time = bool((s.dt.hour != 0).any() or (s.dt.minute != 0).any() or (s.dt.second != 0).any())
    if has_time:
        if s.dt.strftime('%Y-%m-%d %H').nunique() >= 2:
            grans.append(('hour', '%Y-%m-%d %H:00', 'по часам'))
        if (s.dt.strftime('%Y-%m-%d %H:%M').nunique() >= 2 and
                (s.dt.minute.nunique() >= 2 or s.dt.second.nunique() >= 2)):
            grans.append(('minute', '%Y-%m-%d %H:%M', 'по минутам'))
    return grans


def _build_time_charts(df, date_col, num_col, grans):
    if not date_col or not num_col:
        return []
    sub = df.dropna(subset=[date_col, num_col]).copy()
    if sub.empty:
        return []
    charts = []
    MAX_POINTS = 2000
    for gran, fmt, suffix in grans:
        sub['_p'] = sub[date_col].dt.strftime(fmt)
        agg = sub.groupby('_p')[num_col].sum().sort_index()
        if len(agg) < 2 or len(agg) > MAX_POINTS:
            continue
        charts.append({
            'id': f'time_{gran}',
            'type': 'line',
            'granularity': gran,
            'title': f'Динамика {num_col} {suffix}',
            'labels': agg.index.tolist(),
            'data_points': [float(round(x, 2)) for x in agg.values],
        })
    return charts


def _make_age_groups(df: pd.DataFrame, age_col: str) -> pd.Series:
    bins = [0, 18, 25, 35, 45, 55, 65, 120]
    labels = ['<18', '18–24', '25–34', '35–44', '45–54', '55–64', '65+']
    return pd.cut(df[age_col], bins=bins, labels=labels, right=False).astype(str)


# ============================================================
# Главная функция
# ============================================================

def analyze_data(df: pd.DataFrame) -> dict:
    """
    Считает ВСЕ возможные метрики и графики.
    """
    df = df.copy()
    result = {
        'kpis': [],
        'time_charts': [],
        'bar_chart': None,
        'pie_chart': None,
        'hist_chart': None,
        'heatmap': None,
        'diagnostic': {},
        'cross_tables': [],
        'age_groups': None,
        'filters': [],
        'meta': {},
        'raw_data': [],
    }

    if df.empty:
        return result

    # ============================================================
    # 1. Типы колонок
    # ============================================================
    numeric_cols = [
        c for c in df.select_dtypes(include=['number']).columns.tolist()
        if not _is_id_col(c)
    ]
    id_cols = [c for c in df.columns.tolist() if _is_id_col(c)]

    # Категориальная — первая с 2..10 уникальными
    cat_col = None
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if 1 < df[col].nunique() <= 10:
            cat_col = col
            break

    # Дата
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if not date_cols:
        for col in df.select_dtypes(include=['object']).columns:
            name_hint = any(k in str(col).lower() for k in DATE_NAME_HINTS)
            sample = df[col].dropna().astype(str).head(50)
            if sample.empty:
                continue
            has_sep = sample.str.contains(r'[-./:]').any()
            has_digit = sample.str.contains(r'\d').any()
            if name_hint or (has_sep and has_digit):
                parsed = _try_parse_dates(df[col])
                if parsed.notna().mean() > 0.7:
                    df[col] = parsed
                    date_cols.append(col)
                    break
    date_col = date_cols[0] if date_cols else None

    # Роли
    gender_col  = _find_col(df, 'gender')
    payment_col = _find_col(df, 'payment')
    age_col     = _find_col(df, 'age')
    qty_col     = _find_col(df, 'quantity')
    price_col   = _find_col(df, 'price')
    total_col   = _find_col(df, 'total')
    order_id_col = _find_col(df, 'order_id')

    # ============================================================
    # 2. Главная метрика
    # ============================================================
    METRIC_HINTS = ('total', 'amount', 'revenue', 'profit', 'sum',
                    'price', 'итог', 'сумм', 'выруч', 'цен')
    primary_num = None
    for kw in METRIC_HINTS:
        for c in numeric_cols:
            if kw in str(c).lower():
                primary_num = c
                break
        if primary_num:
            break
    if not primary_num and numeric_cols:
        primary_num = numeric_cols[0]

    # ============================================================
    # 3. KPI — полный набор
    # ============================================================
    if primary_num:
        s = df[primary_num].dropna()
        if not s.empty:
            result['kpis'].append({'id': 'sum_primary',
                                    'title': f'Сумма: {primary_num}',
                                    'val': _fmt(s.sum())})
            result['kpis'].append({'id': 'mean_primary',
                                    'title': f'Среднее: {primary_num}',
                                    'val': _fmt(s.mean())})
            result['kpis'].append({'id': 'min_primary',
                                    'title': f'Мин: {primary_num}',
                                    'val': _fmt(s.min())})
            result['kpis'].append({'id': 'max_primary',
                                    'title': f'Макс: {primary_num}',
                                    'val': _fmt(s.max())})
            result['kpis'].append({'id': 'median_primary',
                                    'title': f'Медиана: {primary_num}',
                                    'val': _fmt(s.median())})
            result['kpis'].append({'id': 'std_primary',
                                    'title': f'Ст. откл.: {primary_num}',
                                    'val': _fmt(s.std())})

    result['kpis'].append({'id': 'total_rows',
                            'title': 'Всего записей',
                            'val': f'{len(df):,}'})

    for col in numeric_cols[:5]:
        if col == primary_num:
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        result['kpis'].append({'id': f'sum_{col}',
                                'title': f'Сумма: {col}',
                                'val': _fmt(s.sum())})
        result['kpis'].append({'id': f'mean_{col}',
                                'title': f'Среднее: {col}',
                                'val': _fmt(s.mean())})

    if cat_col and primary_num:
        agg = df.groupby(cat_col)[primary_num].sum().sort_values(ascending=False)
        if not agg.empty:
            top_name, top_value = agg.index[0], agg.iloc[0]
            result['kpis'].append({
                'id': 'top_category',
                'title': f'Топ «{cat_col}» по {primary_num}',
                'val': f'{top_name} · {_fmt(top_value)}'
            })
            total = agg.sum()
            share = (top_value / total * 100) if total else 0
            result['kpis'].append({
                'id': 'top_share',
                'title': f'Доля лидера ({top_name})',
                'val': f'{share:.1f}%'
            })
        result['kpis'].append({
            'id': 'unique_categories',
            'title': f'Уникальных: {cat_col}',
            'val': f'{df[cat_col].nunique()}'
        })

    # ============================================================
    # 4. Временные графики
    # ============================================================
    has_time = False
    grans = []
    if date_col:
        s = df[date_col].dropna()
        if not s.empty:
            has_time = bool((s.dt.hour != 0).any() or
                            (s.dt.minute != 0).any() or
                            (s.dt.second != 0).any())
            grans = _detect_granularities(s)

    result['time_charts'] = _build_time_charts(df, date_col, primary_num, grans)

    # ============================================================
    # 5. Столбчатая по категориям (сумма)
    # ============================================================
    if cat_col and primary_num:
        agg = (df.groupby(cat_col)[primary_num].sum()
               .sort_values(ascending=False).head(15))
        if len(agg) >= 2:
            result['bar_chart'] = {
                'id': 'bar_category',
                'type': 'bar',
                'title': f'Сумма {primary_num} по {cat_col}',
                'labels': agg.index.astype(str).tolist(),
                'data_points': [float(round(x, 2)) for x in agg.values],
            }

    # ============================================================
    # 6. Круговая диаграмма
    # ============================================================
    if cat_col:
        slices = df[cat_col].value_counts().reset_index()
        slices.columns = ['category', 'count']
        result['pie_chart'] = {
            'id': 'pie_category',
            'type': 'doughnut',
            'title': f'Распределение по: {cat_col}',
            'labels': slices['category'].astype(str).tolist(),
            'data_points': [int(x) for x in slices['count'].tolist()],
        }

    # ============================================================
    # 7. Гистограмма главной метрики
    # ============================================================
    if primary_num:
        s = df[primary_num].dropna()
        if len(s) >= 5:
            hist, edges = np.histogram(s, bins=10)
            labels = [f'{edges[i]:.1f}–{edges[i+1]:.1f}' for i in range(len(hist))]
            result['hist_chart'] = {
                'id': 'hist_primary',
                'type': 'bar',
                'title': f'Распределение {primary_num}',
                'labels': labels,
                'data_points': [int(h) for h in hist],
            }

    # ============================================================
    # 8. Heatmap корреляций
    # ============================================================
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).round(2)
        result['heatmap'] = {
            'id': 'corr_heatmap',
            'type': 'heatmap',
            'title': 'Корреляция числовых признаков',
            'columns': corr.columns.tolist(),
            'matrix': corr.values.tolist(),
        }

    # ============================================================
    # 9. Диагностика аномалий
    # ============================================================
    diagnostic = {}

    if order_id_col:
        diagnostic['duplicates'] = {
            'count': int(df[order_id_col].duplicated(keep=False).sum()),
            'unique_duplicated_ids': int(df[order_id_col].duplicated().sum()),
        }
    else:
        diagnostic['duplicates'] = {
            'count': int(df.duplicated().sum()),
            'unique_duplicated_ids': int(df.duplicated().sum()),
        }

    diagnostic['negative_price'] = (
        int((df[price_col] < 0).sum())
        if price_col and pd.api.types.is_numeric_dtype(df[price_col]) else 0
    )
    diagnostic['negative_total'] = (
        int((df[total_col] < 0).sum())
        if total_col and pd.api.types.is_numeric_dtype(df[total_col]) else 0
    )

    if date_col:
        diagnostic['invalid_dates'] = int(df[date_col].isna().sum())
    else:
        diagnostic['invalid_dates'] = 0

    if qty_col:
        if '_raw_qty_text' in df.columns:
            diagnostic['text_quantity'] = int(df['_raw_qty_text'].notna().sum())
        else:
            diagnostic['text_quantity'] = int(df[qty_col].isna().sum())
    else:
        diagnostic['text_quantity'] = 0

    result['diagnostic'] = diagnostic

    # ============================================================
    # 10. Возрастные группы
    # ============================================================
    if age_col and pd.api.types.is_numeric_dtype(df[age_col]):
        try:
            df['age_group'] = _make_age_groups(df, age_col)
            groups = df['age_group'].value_counts().sort_index()
            result['age_groups'] = {
                'id': 'bar_age_group',
                'type': 'bar',
                'title': 'Возрастные группы',
                'labels': groups.index.tolist(),
                'data_points': [int(x) for x in groups.values],
            }
        except Exception:
            pass

    # ============================================================
    # 11. Cross-таблицы
    # ============================================================
    cross = []
    if gender_col and payment_col:
        ct = pd.crosstab(df[gender_col], df[payment_col])
        cross.append({
            'id': 'cross_gender_payment',
            'title': 'Способы оплаты × Пол',
            'rows': ct.index.astype(str).tolist(),
            'columns': ct.columns.astype(str).tolist(),
            'matrix': ct.values.tolist(),
        })
    if gender_col and 'age_group' in df.columns:
        ct = pd.crosstab(df[gender_col], df['age_group'])
        cross.append({
            'id': 'cross_gender_age',
            'title': 'Возрастные группы × Пол',
            'rows': ct.index.astype(str).tolist(),
            'columns': ct.columns.astype(str).tolist(),
            'matrix': ct.values.tolist(),
        })
    if 'age_group' in df.columns and cat_col:
        ct = pd.crosstab(df['age_group'], df[cat_col])
        cross.append({
            'id': 'cross_age_category',
            'title': f'Возрастные группы × {cat_col}',
            'rows': ct.index.astype(str).tolist(),
            'columns': ct.columns.astype(str).tolist(),
            'matrix': ct.values.tolist(),
        })
    result['cross_tables'] = cross

    # ============================================================
    # 12. Фильтры
    # ============================================================
    filter_cols = []
    for col in df.select_dtypes(include=['object', 'category']).columns:
        n = df[col].nunique()
        if 2 <= n <= 30 and col not in filter_cols:
            filter_cols.append(col)
        if len(filter_cols) >= 3:
            break

    # ============================================================
    # 13. Таблица данных
    # ============================================================
    priority = []
    base_priority = (
        ([date_col] if date_col else []) +
        filter_cols +
        ([cat_col] if cat_col else []) +
        numeric_cols +
        id_cols +
        ([age_col, gender_col, payment_col] if any([age_col, gender_col, payment_col]) else []) +
        (['age_group'] if 'age_group' in df.columns else [])
    )
    for c in base_priority:
        if c and c in df.columns and c not in priority:
            priority.append(c)
    MAX_COLS = 12
    table_cols = priority[:MAX_COLS]
    for c in df.columns:
        if len(table_cols) >= MAX_COLS:
            break
        if c not in table_cols:
            table_cols.append(c)

    # ============================================================
    # 14. raw_data (всё нужное для клиентских фильтров и графиков)
    # ============================================================
    needed = []
    extra = (
        table_cols + filter_cols +
        ([date_col] if date_col else []) +
        numeric_cols[:3] +
        ([cat_col] if cat_col else []) +
        ([age_col, gender_col, payment_col, qty_col, price_col, total_col, order_id_col]) +
        (['age_group'] if 'age_group' in df.columns else []) +
        [x for x in df.columns if str(x).startswith('_raw_')]
    )
    for c in extra:
        if c and c in df.columns and c not in needed:
            needed.append(c)

    raw = df[needed].copy()
    for c in raw.select_dtypes(include=['datetime', 'datetimetz']).columns:
        if c == date_col and has_time:
            raw[c] = raw[c].dt.strftime('%Y-%m-%d %H:%M:%S')
        else:
            raw[c] = raw[c].dt.strftime('%Y-%m-%d')
    raw = raw.astype(object).where(pd.notna(raw), None)

    result['raw_data'] = raw.to_dict(orient='records')
    result['filters'] = [
        {'col': c, 'options': sorted(map(str, df[c].dropna().unique().tolist()))}
        for c in filter_cols
    ]

    # ============================================================
    # 15. meta — все роли и списки
    # ============================================================
    result['meta'] = {
        'row_count': len(df),
        'columns': df.columns.tolist(),
        'numeric_col': primary_num,
        'numeric_cols': numeric_cols[:3],
        'all_numeric_cols': numeric_cols,
        'id_cols': id_cols,
        'cat_col': cat_col,
        'date_col': date_col,
        'gender_col': gender_col,
        'payment_col': payment_col,
        'age_col': age_col,
        'qty_col': qty_col,
        'price_col': price_col,
        'total_col': total_col,
        'order_id_col': order_id_col,
        'granularities': [g[0] for g in grans],
        'has_time': has_time,
        'filter_cols': filter_cols,
        'table_cols': table_cols,
        'has_age_group': 'age_group' in df.columns,
    }

    return result
