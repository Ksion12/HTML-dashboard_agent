import pandas as pd
import numpy as np
import json


def _fmt(x, decimals: int = 2) -> str:
    if pd.isna(x):
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if abs(x) == int(abs(x)):
        return f"{int(x):,}"
    return f"{x:,.{decimals}f}"


def analyze_data(df: pd.DataFrame) -> dict:
    result = {
        "kpis": [],
        "line_chart": None,
        "pie_chart": None,
        "filters": [],
        "meta": {},
        "raw_data": [],
    }

    if df.empty:
        return result

    # ---------- 1. Типы колонок ----------
    numeric_cols = [
        c for c in df.select_dtypes(include=['number']).columns.tolist()
        if not str(c).lower().endswith('id') and str(c).lower() != 'id'
    ]

    cat_col = None
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if 1 < df[col].nunique() <= 10:
            cat_col = col
            break

    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    date_col = date_cols[0] if date_cols else None

    # ---------- 2. KPI (первичный рендер) ----------
    result["kpis"].append({"title": "Всего записей", "val": f"{len(df):,}"})

    for i, col in enumerate(numeric_cols[:3]):
        s = df[col].dropna()
        if s.empty:
            continue
        result["kpis"].append({"title": f"Сумма: {col}", "val": _fmt(s.sum())})
        result["kpis"].append({"title": f"Среднее: {col}", "val": _fmt(s.mean())})
        if i == 0:
            result["kpis"].append({"title": f"Мин: {col}", "val": _fmt(s.min())})
            result["kpis"].append({"title": f"Макс: {col}", "val": _fmt(s.max())})
            result["kpis"].append({"title": f"Медиана: {col}", "val": _fmt(s.median())})
            result["kpis"].append({"title": f"Ст. откл.: {col}", "val": _fmt(s.std())})

    if cat_col and numeric_cols:
        num_col = numeric_cols[0]
        agg = df.groupby(cat_col)[num_col].sum().sort_values(ascending=False)
        if not agg.empty:
            top_name, top_value = agg.index[0], agg.iloc[0]
            result["kpis"].append({
                "title": f"Топ «{cat_col}» по {num_col}",
                "val": f"{top_name} · {_fmt(top_value)}",
            })
            total = agg.sum()
            share = (top_value / total * 100) if total else 0
            result["kpis"].append({
                "title": f"Доля лидера ({top_name})",
                "val": f"{share:.1f}%",
            })
        result["kpis"].append({
            "title": f"Уникальных: {cat_col}",
            "val": f"{df[cat_col].nunique()}",
        })

    # ---------- 3. Динамика ----------
    if date_col and numeric_cols:
        num_col = numeric_cols[0]
        clean_df = df.dropna(subset=[date_col, num_col]).copy()
        if not clean_df.empty:
            clean_df['_period'] = clean_df[date_col].dt.strftime('%Y-%m')
            dyn = clean_df.groupby('_period')[num_col].sum().reset_index()
            result["line_chart"] = {
                "title": f"Динамика {num_col} по месяцам",
                "labels": dyn['_period'].tolist(),
                "data_points": [float(x) for x in dyn[num_col].round(2).tolist()],
            }

    # ---------- 4. Срез ----------
    if cat_col:
        slices = df[cat_col].value_counts().reset_index()
        slices.columns = ['category', 'count']
        result["pie_chart"] = {
            "title": f"Распределение по: {cat_col}",
            "labels": slices['category'].astype(str).tolist(),
            "data_points": [int(x) for x in slices['count'].tolist()],
        }

    # ---------- 5. Данные и метаданные для клиентских фильтров ----------
    filter_cols = []
    for col in df.select_dtypes(include=['object', 'category']).columns:
        n = df[col].nunique()
        if 2 <= n <= 30 and col not in filter_cols:
            filter_cols.append(col)
        if len(filter_cols) >= 3:
            break

    # Колонки, которые реально нужны браузеру
    needed = []
    for c in filter_cols + ([date_col] if date_col else []) + numeric_cols[:3] + ([cat_col] if cat_col else []):
        if c and c not in needed:
            needed.append(c)

    raw = df[needed].copy()
    # Даты -> строки YYYY-MM-DD (для сравнения в JS)
    for c in raw.select_dtypes(include=['datetime', 'datetimetz']).columns:
        raw[c] = raw[c].dt.strftime('%Y-%m-%d')
    # NaN -> None (иначе tojson вставит NaN, который ломает JS)
    raw = raw.astype(object).where(pd.notna(raw), None)

    result["raw_data"] = raw.to_dict(orient='records')
    result["filters"] = [
        {"col": c, "options": sorted(map(str, df[c].dropna().unique().tolist()))}
        for c in filter_cols
    ]
    result["meta"] = {
        "numeric_col": numeric_cols[0] if numeric_cols else None,
        "cat_col": cat_col,
        "date_col": date_col,
        "filter_cols": filter_cols,
    }

    return result
