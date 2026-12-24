"""
Навык «Бизнес-аналитик».

Читает ТЗ (instructions/brief.md) и выбирает из полного набора
рассчитанных метрик (результат auto_analyzer) те, что нужны пользователю.

Возвращает «план дашборда» — словарь, который шаблон dashboard.html
использует для рендера.
"""

from __future__ import annotations
import re
import os


# ---------- Ключевые слова для интерпретации ТЗ ----------

KEYWORDS = {
    # KPI
    'sum':       ['сумм', 'выручк', 'оборот', 'total', 'revenue', 'amount'],
    'mean':      ['средн', 'average', 'avg'],
    'min':       ['мин', 'min'],
    'max':       ['макс', 'max'],
    'median':    ['медиан', 'median'],
    'std':       ['отклон', 'разброс', 'std'],
    'top_cat':   ['топ', 'лидер', 'top'],
    'share':     ['доля', 'процент', 'share'],

    # Графики
    'time':      ['динамик', 'тренд', 'времен', 'по месяцам', 'по годам', 'по дням', 'time', 'trend'],
    'bar':       ['столбч', 'сравн', 'распредел', 'топ категор', 'bar', 'сравн'],
    'pie':       ['кругов', 'доля', 'структур', 'распредел', 'pie', 'doughnut'],
    'hist':      ['гистограмм', 'распределение числ', 'hist'],
    'heatmap':   ['корреляц', 'heatmap', 'heat map'],

    # Таблица
    'table':     ['таблиц', 'table', 'список', 'детализац', 'деталей'],

    # Отключения
    'no_table':  ['без таблиц', 'без таблицы', 'без детализации', 'no table'],
    'no_age':    ['без возраст', 'возраст не'],
    'compact':   ['компакт', 'кратк', 'минимал', 'compact'],
    'full':      ['полн', 'подробн', 'детальн', 'full'],
}


def _norm(s: str) -> str:
    return str(s).lower().strip()


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(kw in text for kw in keywords)


def _pick_primary_metric(df_columns: list[str], brief: str, numeric_cols: list[str]) -> str | None:
    """Выбор главной метрики: по упоминанию в ТЗ, иначе первая числовая."""
    if not numeric_cols:
        return None
    b = _norm(brief)
    for col in numeric_cols:
        if _norm(col) in b:
            return col
    # По «метрическим» именам
    for kw in ('total', 'amount', 'revenue', 'profit', 'sum', 'выруч', 'сумм'):
        for col in numeric_cols:
            if kw in _norm(col):
                return col
    return numeric_cols[0]


def analyze_brief(brief_text: str, analysis: dict, df_columns: list[str]) -> dict:
    b = _norm(brief_text or '')
    compact = _contains_any(b, KEYWORDS['compact'])
    full = _contains_any(b, KEYWORDS['full'])

    numeric_cols = analysis.get('meta', {}).get('all_numeric_cols', [])
    has_time = bool(analysis.get('time_charts'))
    has_bar = bool(analysis.get('bar_chart'))
    has_pie = bool(analysis.get('pie_chart'))
    has_hist = bool(analysis.get('hist_chart'))
    has_heatmap = bool(analysis.get('heatmap'))

    kpis_all = analysis.get('kpis', [])

    # ---------- KPI ----------
    if compact or _contains_any(b, ['только сумм', 'только выручк', 'минимум']):
        kpis = [k for k in kpis_all if k['id'] in ('sum_primary', 'total_rows')]
    elif full:
        kpis = kpis_all
    else:
        kpis = kpis_all
        if _contains_any(b, KEYWORDS['no_age']):
            kpis = [k for k in kpis if 'возраст' not in k['title'].lower()
                    and 'age' not in k['title'].lower()]

    # ---------- Графики ----------
    charts = []

    wants_time = _contains_any(b, KEYWORDS['time'])
    wants_bar = _contains_any(b, KEYWORDS['bar'])
    wants_pie = _contains_any(b, KEYWORDS['pie'])
    wants_hist = _contains_any(b, KEYWORDS['hist'])
    wants_heatmap = _contains_any(b, KEYWORDS['heatmap'])

    # В компактном режиме — только один график (тренд)
    if compact:
        if has_time:
            charts.extend(analysis['time_charts'])
        # остальные графики в compact не добавляем
    else:
        if has_time and (wants_time or full):
            charts.extend(analysis['time_charts'])
        if has_bar and (wants_bar or full):
            charts.append(analysis['bar_chart'])
        if has_pie and (wants_pie or full):
            charts.append(analysis['pie_chart'])
        if has_hist and (wants_hist or full):
            charts.append(analysis['hist_chart'])
        if has_heatmap and (wants_heatmap or full):
            charts.append(analysis['heatmap'])

    # ---------- Таблица ----------
    if compact or _contains_any(b, KEYWORDS['no_table']):
        show_table = False
    else:
        show_table = True

    # ---------- Фильтры ----------
    show_filters = False
    if not compact:
        if _contains_any(b, ['без фильтр', 'без фильтров']):
            show_filters = False
        elif analysis.get('filters') or analysis.get('meta', {}).get('date_col'):
            show_filters = True

    # ---------- Заголовок ----------
    title = analysis.get('meta', {}).get('title', 'Аналитический дашборд')
    subtitle = ''
    m = re.search(r'цель[:\s]+([^\n]+)', b)
    if m:
        subtitle = m.group(1).strip().capitalize()

    return {
        'kpis': kpis,
        'charts': charts,
        'show_table': show_table,
        'show_filters': show_filters,
        'title': title,
        'subtitle': subtitle,
        'primary_metric': _pick_primary_metric(df_columns, brief_text or '', numeric_cols),
    }


def load_brief(path: str = 'instructions/brief.md') -> str:
    if not path or not os.path.exists(path):
        return ''
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()