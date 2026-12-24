import pandas as pd
import numpy as np
import re


DATE_HINTS = ['date', 'дата', 'time', 'время', 'month', 'месяц', 'year', 'год',
              'day', 'день', 'hour', 'час', 'timestamp', 'dt', 'period']

ROLE_HINTS = {
    'gender':   ['gender', 'sex', 'пол'],
    'payment':  ['payment', 'pay', 'оплат', 'способ'],
    'age':      ['age', 'возраст'],
    'salary':   ['salary', 'зарплат', 'оклад'],
    'exp':      ['experience', 'exp', 'стаж'],
    'quantity': ['quantity', 'qty', 'кол'],
    'price':    ['price', 'цен'],
    'total':    ['total', 'сумм', 'итог'],
    'name':     ['name', 'имя', 'фио', 'сотрудник', 'клиент'],
    'category': ['category', 'катег', 'product', 'товар', 'тип', 'type',
                 'department', 'департамент', 'отдел', 'групп'],
    'order_id': ['order', 'заказ'],
}

_NON_ID_WORDS = {'valid', 'paid', 'liquid', 'grid', 'void', 'humid',
                 'solid', 'rapid', 'hybrid', 'timid', 'stupid', 'splendid'}


def _tokens(name):
    s = re.sub(r'([a-zа-я])([A-ZА-Я])', r'\1_\2', str(name))
    return re.findall(r'[a-zа-я0-9]+', s.lower())


def _find_col(df, role):
    for h in ROLE_HINTS.get(role, []):
        for c in df.columns:
            cn = str(c).lower()
            if h == 'пол':
                if any(t == 'пол' for t in _tokens(c)):
                    return c
            elif h in cn:
                return c
    return None


def _is_id_col(col):
    c = str(col).lower().strip()
    if c in ('id', 'uuid', 'guid'):
        return True
    if c.endswith(('_id', '-id', 'ид')) or c.startswith(('id_', 'id-')):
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
    a = abs(x)
    s = '-' if x < 0 else ''
    if a > 1_000_000_000:
        return f"{s}{a/1_000_000_000:.1f}".replace('.', ',') + " млрд."
    if a > 1_000_000:
        return f"{s}{a/1_000_000:.1f}".replace('.', ',') + " млн."
    if a > 1_000:
        return f"{s}{a/1_000:.1f}".replace('.', ',') + " тыс."
    if a == int(a):
        return f"{s}{int(a):,}".replace(',', ' ')
    return f"{s}{a:,.{decimals}f}".replace(',', ' ').replace('.', ',')


def _semantic(mid, val):
    n = str(mid).lower()
    if any(k in n for k in ('missing', 'incomplete', 'negative', 'duplicate',
                             'error', 'invalid', 'text_qty')):
        return 'negative' if val and val > 0 else None
    if n.startswith(('sum_', 'mean_', 'min_', 'max_', 'median_')):
        return 'positive' if val and val > 0 else ('negative' if val and val < 0 else None)
    return None


def _try_dates(s):
    s = s.astype(str).str.strip().replace(['nan', 'None', '', ' ', '-', '.'], np.nan)
    try:
        return pd.to_datetime(s, errors='coerce', dayfirst=True, format='mixed')
    except Exception:
        return pd.to_datetime(s, errors='coerce', dayfirst=True)


def _granularities(s):
    s = s.dropna()
    if s.empty:
        return []
    g = []
    if s.dt.year.nunique() >= 2: g.append(('year', '%Y', 'по годам'))
    if s.dt.strftime('%Y-%m').nunique() >= 2: g.append(('month', '%Y-%m', 'по месяцам'))
    if s.dt.strftime('%Y-%m-%d').nunique() >= 2: g.append(('day', '%Y-%m-%d', 'по дням'))
    if (s.dt.hour != 0).any() or (s.dt.minute != 0).any():
        if s.dt.strftime('%Y-%m-%d %H').nunique() >= 2:
            g.append(('hour', '%Y-%m-%d %H:00', 'по часам'))
    return g


def _age_groups(df, col):
    bins = [0, 18, 25, 35, 45, 55, 65, 120]
    labels = ['<18', '18–24', '25–34', '35–44', '45–54', '55–64', '65+']
    return pd.cut(df[col], bins=bins, labels=labels, right=False).astype(str)


def analyze_data(df: pd.DataFrame) -> dict:
    df = df.copy()
    if df.empty:
        return {'metrics': {}, 'datasets': {}, 'tables': {},
                'meta': {}, 'raw_data': [], 'filters': []}

    # ---------- Роли колонок ----------
    numeric_cols = [c for c in df.select_dtypes(include='number').columns if not _is_id_col(c)]
    id_cols = [c for c in df.columns if _is_id_col(c)]

    cat_col = None
    for c in df.select_dtypes(include=['object', 'category']).columns:
        if 1 < df[c].nunique() <= 15:
            cat_col = c
            break

    date_col = None
    for c in df.select_dtypes(include=['datetime', 'datetimetz']).columns:
        date_col = c
        break
    if date_col is None:
        for c in df.select_dtypes(include='object').columns:
            if any(h in str(c).lower() for h in DATE_HINTS):
                p = _try_dates(df[c])
                if p.notna().mean() > 0.5:
                    df[c] = p
                    date_col = c
                    break

    gender_col  = _find_col(df, 'gender')
    payment_col = _find_col(df, 'payment')
    age_col     = _find_col(df, 'age')
    salary_col  = _find_col(df, 'salary')
    exp_col     = _find_col(df, 'exp')
    qty_col     = _find_col(df, 'quantity')
    price_col   = _find_col(df, 'price')
    total_col   = _find_col(df, 'total')
    order_id_col = _find_col(df, 'order_id')
    name_col    = _find_col(df, 'name')

    primary = None
    for kw in ('total', 'salary', 'amount', 'revenue', 'profit', 'sum',
               'price', 'cost', 'income', 'value',
               'выруч', 'зарплат', 'сумм', 'цен', 'итог'):
        for c in numeric_cols:
            if kw in str(c).lower():
                primary = c
                break
        if primary:
            break
    if not primary and numeric_cols:
        primary = numeric_cols[0]

    total_rows = len(df)

    # ==================================================================
    # БИБЛИОТЕКА МЕТРИК (KPI)
    # ==================================================================
    metrics = {}
    metrics['total_rows'] = {
        'title': 'Всего записей', 'val': f'{total_rows:,}',
        'numeric': total_rows, 'tags': ['base'], 'semantic': None,
    }

    if primary:
        s = df[primary].dropna()
        if not s.empty:
            for mid, title, val in [
                ('sum_primary',    f'Сумма: {primary}',    _fmt(s.sum())),
                ('mean_primary',   f'Среднее: {primary}',  _fmt(s.mean())),
                ('min_primary',    f'Мин: {primary}',      _fmt(s.min())),
                ('max_primary',    f'Макс: {primary}',     _fmt(s.max())),
                ('median_primary', f'Медиана: {primary}',  _fmt(s.median())),
                ('std_primary',    f'Ст. откл.: {primary}', _fmt(s.std())),
            ]:
                num_val = float({'sum_primary': s.sum(), 'mean_primary': s.mean(),
                                 'min_primary': s.min(), 'max_primary': s.max(),
                                 'median_primary': s.median(), 'std_primary': s.std()}[mid])
                metrics[mid] = {
                    'title': title, 'val': val, 'numeric': num_val,
                    'tags': ['primary', mid.split('_')[0]],
                    'semantic': _semantic(mid, num_val),
                }

    # Топ-категория
    if cat_col and primary:
        agg = df.groupby(cat_col)[primary].sum().sort_values(ascending=False)
        if not agg.empty:
            top_name, top_val = agg.index[0], agg.iloc[0]
            total_agg = agg.sum()
            metrics['top_category'] = {
                'title': f'Топ «{cat_col}»', 'val': f'{top_name} · {_fmt(top_val)}',
                'numeric': float(top_val), 'tags': ['category', 'top'], 'semantic': None,
            }
            share = (top_val / total_agg * 100) if total_agg else 0
            metrics['top_share'] = {
                'title': f'Доля лидера ({top_name})', 'val': f'{share:.1f}%',
                'numeric': round(share, 1), 'tags': ['category', 'top'], 'semantic': None,
            }
        metrics['unique_categories'] = {
            'title': f'Уникальных: {cat_col}', 'val': f'{df[cat_col].nunique()}',
            'numeric': int(df[cat_col].nunique()), 'tags': ['category'], 'semantic': None,
        }

    # Data Quality метрики
    dq_key_cols = [c for c in df.columns
                   if not _is_id_col(c) and 'name' not in str(c).lower()
                   and not str(c).lower() in ('имя', 'фио')]

    missing_by_col = {c: int(df[c].isna().sum()) for c in df.columns
                      if df[c].isna().sum() > 0}
    total_missing = int(sum(missing_by_col.values()))

    if total_missing > 0:
        metrics['missing_total'] = {
            'title': 'Пропусков всего', 'val': f'{total_missing:,}',
            'numeric': total_missing, 'tags': ['missing'], 'semantic': 'negative',
        }

    incomplete_count = 0
    for _, row in df.iterrows():
        cnt = sum(1 for c in dq_key_cols if pd.isna(row[c]))
        if cnt >= 2:
            incomplete_count += 1
    if incomplete_count > 0:
        metrics['incomplete_count'] = {
            'title': 'Записей с ≥2 пропусками', 'val': f'{incomplete_count:,}',
            'numeric': incomplete_count, 'tags': ['missing', 'incomplete'],
            'semantic': 'negative',
        }

    dup_count = int(df[order_id_col].duplicated(keep=False).sum()) if order_id_col \
                else int(df.duplicated(keep=False).sum())
    if dup_count > 0:
        metrics['duplicates_count'] = {
            'title': 'Дубликатов', 'val': f'{dup_count:,}',
            'numeric': dup_count, 'tags': ['duplicate'], 'semantic': 'negative',
        }

    neg_total = int(sum((df[c] < 0).sum() for c in numeric_cols))
    if neg_total > 0:
        metrics['negative_count'] = {
            'title': 'Отрицательных значений', 'val': f'{neg_total:,}',
            'numeric': neg_total, 'tags': ['negative'], 'semantic': 'negative',
        }

    # ==================================================================
    # БИБЛИОТЕКА ДАТАСЕТОВ (графики)
    # ==================================================================
    datasets = {}

    # --- time_* ---
    if date_col and primary:
        s = df[date_col].dropna()
        if not s.empty:
            for gran, fmt, suf in _granularities(s):
                sub = df.dropna(subset=[date_col, primary]).copy()
                sub['_p'] = sub[date_col].dt.strftime(fmt)
                agg = sub.groupby('_p')[primary].sum().sort_index()
                if 2 <= len(agg) <= 2000:
                    datasets[f'time_{gran}'] = {
                        'type': 'line',
                        'title': f'Динамика {primary} {suf}',
                        'labels': agg.index.tolist(),
                        'values': [float(round(x, 2)) for x in agg.values],
                        'tags': ['time', gran, 'primary'],
                        'color_mode': 'primary',
                        'build_spec': {'kind': 'time_agg', 'time_col': date_col,
                                       'value_col': primary, 'granularity': gran, 'agg': 'sum'},
                    }

    # --- bar_sum_primary_by_category ---
    if cat_col and primary:
        agg = df.groupby(cat_col)[primary].sum().sort_values(ascending=False).head(15)
        if len(agg) >= 2:
            datasets['bar_sum_primary_by_category'] = {
                'type': 'bar',
                'title': f'Сумма {primary} по {cat_col}',
                'labels': agg.index.astype(str).tolist(),
                'values': [float(round(x, 2)) for x in agg.values],
                'tags': ['category', 'primary', 'sum'],
                'color_mode': 'category',
                'build_spec': {'kind': 'group_agg', 'group_by': cat_col,
                               'value_col': primary, 'agg': 'sum', 'color_mode': 'category'},
            }
            avg = df.groupby(cat_col)[primary].mean().sort_values(ascending=False).head(15)
            datasets['bar_mean_primary_by_category'] = {
                'type': 'bar',
                'title': f'Среднее {primary} по {cat_col}',
                'labels': avg.index.astype(str).tolist(),
                'values': [float(round(x, 2)) for x in avg.values],
                'tags': ['category', 'primary', 'mean'],
                'color_mode': 'category',
                'build_spec': {'kind': 'group_agg', 'group_by': cat_col,
                               'value_col': primary, 'agg': 'mean', 'color_mode': 'category'},
            }

    # --- pie_count_by_category ---
    if cat_col:
        vc = df[cat_col].value_counts()
        if len(vc) >= 2:
            datasets['pie_count_by_category'] = {
                'type': 'doughnut',
                'title': f'Распределение по: {cat_col}',
                'labels': vc.index.astype(str).tolist(),
                'values': [int(x) for x in vc.values],
                'tags': ['category', 'distribution'],
                'color_mode': 'category',
                'build_spec': {'kind': 'count_by_group', 'group_by': cat_col,
                               'color_mode': 'category'},
            }

    # --- pie_count_by_gender ---
    if gender_col:
        vc = df[gender_col].value_counts()
        if len(vc) >= 2:
            datasets['pie_count_by_gender'] = {
                'type': 'doughnut',
                'title': 'Распределение по полу',
                'labels': vc.index.astype(str).tolist(),
                'values': [int(x) for x in vc.values],
                'tags': ['gender', 'distribution'],
                'color_mode': 'category',
                'build_spec': {'kind': 'count_by_group', 'group_by': gender_col,
                               'color_mode': 'category'},
            }

    # --- bar_count_by_age_group ---
    if age_col and pd.api.types.is_numeric_dtype(df[age_col]):
        df['age_group'] = _age_groups(df, age_col)
        vc = df['age_group'].value_counts().sort_index()
        datasets['bar_count_by_age_group'] = {
            'type': 'bar',
            'title': 'Возрастные группы',
            'labels': vc.index.tolist(),
            'values': [int(x) for x in vc.values],
            'tags': ['age', 'distribution'],
            'color_mode': 'category',
            'build_spec': {'kind': 'count_by_group', 'group_by': 'age_group',
                           'color_mode': 'category'},
        }

    # --- bar_gender_payment (мультисерия) ---
    if gender_col and payment_col:
        ct = pd.crosstab(df[payment_col], df[gender_col])
        datasets['bar_gender_payment'] = {
            'type': 'bar',
            'title': 'Способы оплаты по полу',
            'labels': ct.index.astype(str).tolist(),
            'series': [{'name': str(col), 'values': [int(x) for x in ct[col].values]}
                       for col in ct.columns],
            'tags': ['gender', 'payment', 'distribution'],
            'color_mode': 'category',
            'build_spec': {'kind': 'group_agg_series',
                           'group_by': payment_col, 'series': gender_col, 'agg': 'count'},
        }

    # --- bar_missing_by_column ---
    if missing_by_col:
        items = sorted(missing_by_col.items(), key=lambda x: -x[1])
        datasets['bar_missing_by_column'] = {
            'type': 'bar',
            'title': 'Пропуски по столбцам',
            'labels': [k for k, _ in items],
            'values': [int(v) for _, v in items],
            'tags': ['missing'],
            'color_mode': 'negative',
            'build_spec': {'kind': 'missing_by_col',
                           'columns': list(missing_by_col.keys())},
        }

    # --- hist_primary ---
    if primary:
        s = df[primary].dropna()
        if len(s) >= 5:
            hist, edges = np.histogram(s, bins=10)
            labels = [f'{edges[i]:.1f}–{edges[i+1]:.1f}' for i in range(len(hist))]
            datasets['hist_primary'] = {
                'type': 'bar',
                'title': f'Распределение {primary}',
                'labels': labels,
                'values': [int(h) for h in hist],
                'tags': ['distribution', 'primary'],
                'color_mode': 'primary',
                'build_spec': {'kind': 'histogram', 'value_col': primary, 'bins': 10},
            }

    # --- heatmap_numeric ---
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).round(2)
        datasets['heatmap_numeric'] = {
            'type': 'heatmap',
            'title': 'Корреляция числовых признаков',
            'columns': corr.columns.tolist(),
            'matrix': corr.values.tolist(),
            'tags': ['correlation'],
            'build_spec': None,   # статичный
        }

    # ==================================================================
    # БИБЛИОТЕКА ТАБЛИЦ
    # ==================================================================
    tables = {}

    if missing_by_col:
        tables['missing_summary'] = {
            'title': 'Сводка пропусков по столбцам',
            'columns': ['Столбец', 'Пропусков', 'Доля, %'],
            'rows': [
                {'Столбец': c, 'Пропусков': v, 'Доля, %': round(v / total_rows * 100, 1)}
                for c, v in sorted(missing_by_col.items(), key=lambda x: -x[1])
            ],
            'tags': ['missing', 'summary'],
        }

    if incomplete_count > 0:
        id_for_table = id_cols[0] if id_cols else None
        cols = ['ID', 'Name', 'Пропущено', 'Отсутствуют поля'] if id_for_table and name_col \
               else ['Пропущено', 'Отсутствуют поля']
        rows = []
        for _, row in df.iterrows():
            miss = [c for c in dq_key_cols if pd.isna(row[c])]
            if len(miss) >= 2:
                rec = {'Пропущено': len(miss), 'Отсутствуют поля': ', '.join(miss)}
                if id_for_table: rec['ID'] = row[id_for_table]
                if name_col: rec['Name'] = row[name_col]
                rows.append(rec)
        tables['incomplete_rows'] = {
            'title': 'Записи с 2+ пропусками',
            'columns': cols,
            'rows': rows[:200],
            'tags': ['missing', 'incomplete'],
        }

    if dup_count > 0:
        dup = df[df.duplicated(keep=False)].head(100)
        show_cols = df.columns.tolist()[:8]
        tables['duplicate_rows'] = {
            'title': 'Дубликаты',
            'columns': show_cols,
            'rows': dup[show_cols].astype(object).where(pd.notna(dup[show_cols]), None).to_dict(orient='records'),
            'tags': ['duplicate'],
        }

    if gender_col and payment_col:
        ct = pd.crosstab(df[gender_col], df[payment_col])
        tables['cross_gender_payment'] = {
            'title': 'Пол × Способ оплаты',
            'type': 'cross',
            'columns': [''] + ct.columns.astype(str).tolist(),
            'rows': [
                {'': str(idx), **{str(c): int(ct.loc[idx, c]) for c in ct.columns}}
                for idx in ct.index
            ],
            'tags': ['gender', 'payment'],
        }

    # ==================================================================
    # RAW_DATA и FILTERS
    # ==================================================================
    filter_cols = []
    for c in df.select_dtypes(include=['object', 'category']).columns:
        n = df[c].nunique()
        if 2 <= n <= 30 and c not in filter_cols:
            filter_cols.append(c)
        if len(filter_cols) >= 3:
            break

    needed = []
    if len(df.columns) <= 25:
        needed = df.columns.tolist()
    else:
        for c in (df.columns[:12].tolist() + filter_cols +
                  [date_col, gender_col, payment_col, age_col, cat_col,
                   primary, salary_col, exp_col]):
            if c and c in df.columns and c not in needed:
                needed.append(c)

    raw = df[needed].copy()
    for c in raw.select_dtypes(include=['datetime', 'datetimetz']).columns:
        raw[c] = raw[c].dt.strftime('%Y-%m-%d %H:%M:%S' if (
            raw[c].dt.hour != 0).any() or (raw[c].dt.minute != 0).any() else '%Y-%m-%d')
    raw = raw.astype(object).where(pd.notna(raw), None)

    # ==================================================================
    # META
    # ==================================================================
    meta = {
        'row_count': total_rows,
        'columns': df.columns.tolist(),
        'numeric_col': primary,
        'all_numeric_cols': numeric_cols,
        'id_cols': id_cols,
        'cat_col': cat_col,
        'date_col': date_col,
        'gender_col': gender_col,
        'payment_col': payment_col,
        'age_col': age_col,
        'salary_col': salary_col,
        'exp_col': exp_col,
        'name_col': name_col,
        'dq_key_cols': [str(c) for c in dq_key_cols],
        'filter_cols': filter_cols,
    }

    return {
        'metrics': metrics,
        'datasets': datasets,
        'tables': tables,
        'meta': meta,
        'raw_data': raw.to_dict(orient='records'),
        'filters': [{'col': c, 'options': sorted(map(str, df[c].dropna().unique().tolist()))}
                    for c in filter_cols],
    }
