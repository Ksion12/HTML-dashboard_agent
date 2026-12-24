from __future__ import annotations
import re
import os


# Ключевые слова ТЗ → теги (универсальная привязка, не к конкретному ТЗ)
KEYWORD_TAGS = {
    'пол': ['gender'], 'gender': ['gender'], 'sex': ['gender'],
    'мужчин': ['gender'], 'женщин': ['gender'],

    'возраст': ['age'], 'age': ['age'],

    'оплат': ['payment'], 'payment': ['payment'], 'способ': ['payment'],

    'категор': ['category'], 'category': ['category'], 'товар': ['category'],
    'департамент': ['category'], 'department': ['category'], 'отдел': ['category'],

    'пропуск': ['missing'], 'missing': ['missing'], 'неполн': ['missing', 'incomplete'],
    'пустых': ['missing'], 'отсутств': ['missing'],

    'дубликат': ['duplicate'], 'duplicate': ['duplicate'], 'повтор': ['duplicate'],

    'отрицат': ['negative'], 'negative': ['negative'],

    'динамик': ['time'], 'тренд': ['time'], 'по месяцам': ['time'],
    'по годам': ['time'], 'по дням': ['time'], 'времен': ['time'],

    'корреляц': ['correlation'], 'correlation': ['correlation'],
    'heatmap': ['correlation'], 'зависимост': ['correlation'],

    'распредел': ['distribution'], 'distribution': ['distribution'],
    'доля': ['distribution'], 'структур': ['distribution'],

    'топ': ['top'], 'top': ['top'], 'лидер': ['top'],

    'зарплат': ['primary'], 'salary': ['primary'],
    'выручк': ['primary'], 'revenue': ['primary'], 'сумм': ['primary'],
}


# Приоритет датасетов по тегам — какие показывать первыми, если ТЗ просит тег
TAG_DATASET_PRIORITY = {
    'gender':       ['pie_count_by_gender'],
    'age':          ['bar_count_by_age_group'],
    'payment':      ['bar_gender_payment'],
    'category':     ['bar_sum_primary_by_category', 'bar_mean_primary_by_category',
                     'pie_count_by_category'],
    'time':         ['time_month', 'time_year', 'time_day', 'time_hour'],
    'missing':      ['bar_missing_by_column'],
    'correlation':  ['heatmap_numeric'],
    'distribution': ['pie_count_by_category', 'pie_count_by_gender', 'hist_primary'],
    'primary':      ['hist_primary'],
}

TAG_TABLE_PRIORITY = {
    'missing':     ['missing_summary', 'incomplete_rows'],
    'incomplete':  ['incomplete_rows'],
    'duplicate':   ['duplicate_rows'],
    'gender':      ['cross_gender_payment'],
}


def _norm(s): return str(s).lower().strip()


def _mentioned_tags(brief: str) -> set:
    b = _norm(brief)
    tags = set()
    for kw, tlist in KEYWORD_TAGS.items():
        if kw in b:
            tags.update(tlist)
    return tags


def _extract_period(text):
    months = {'янв': 1, 'фев': 2, 'мар': 3, 'апр': 4, 'май': 5, 'июн': 6,
              'июл': 7, 'авг': 8, 'сен': 9, 'окт': 10, 'ноя': 11, 'дек': 12}
    m = re.search(r'с\s+([а-я]+)\s+по\s+([а-я]+)\s+(\d{4})', text)
    if not m:
        return None
    m1, m2, year = m.group(1), m.group(2), int(m.group(3))
    sm = next((v for k, v in months.items() if m1.startswith(k)), None)
    em = next((v for k, v in months.items() if m2.startswith(k)), None)
    if not sm or not em:
        return None
    start = f'{year}-{sm:02d}-01'
    end = f'{year}-12-31' if em == 12 else f'{year}-{em+1:02d}-01'
    return start, end


def analyze_brief(brief_text: str, analysis: dict, df_columns: list[str]) -> dict:
    b = _norm(brief_text or '')
    tags = _mentioned_tags(brief_text or '')
    meta = analysis.get('meta', {})
    metrics = analysis.get('metrics', {})
    datasets = analysis.get('datasets', {})
    tables = analysis.get('tables', {})

    # ---------- Заголовок ----------
    title = 'Аналитический дашборд'
    subtitle = ''
    if 'missing' in tags or 'duplicate' in tags or 'negative' in tags:
        title = 'Data Quality Dashboard'
        subtitle = 'Мониторинг «здоровья» данных'
    elif 'gender' in tags and ('age' in tags or 'payment' in tags):
        title = 'Профиль покупателя'
        subtitle = 'Распределение по полу, возрасту и оплате'
    elif 'category' in tags and 'primary' in tags:
        title = 'Продажи по категориям'
        subtitle = 'Лидеры по объёму и среднему чеку'

    # ---------- Выбор KPI ----------
    kpi_ids = []
    if 'total_rows' in metrics:
        kpi_ids.append('total_rows')

    def _add_if(mid):
        if mid in metrics and mid not in kpi_ids:
            kpi_ids.append(mid)

    # Если тег «primary» или ничего не указано — базовая статистика по метрике
    if 'primary' in tags or not tags:
        for mid in ('sum_primary', 'mean_primary', 'min_primary', 'max_primary'):
            _add_if(mid)
        if 'distribution' in tags or 'correlation' in tags or 'top' in tags:
            for mid in ('median_primary', 'std_primary'):
                _add_if(mid)

    if 'missing' in tags:
        _add_if('missing_total')
        _add_if('incomplete_count')
    if 'duplicate' in tags:
        _add_if('duplicates_count')
    if 'negative' in tags:
        _add_if('negative_count')
    if 'top' in tags or 'category' in tags:
        _add_if('top_category')
        _add_if('top_share')
        _add_if('unique_categories')

    # ---------- Выбор датасетов (графиков) ----------
    chart_specs = []
    added_ds = set()

    for tag in tags:
        for did in TAG_DATASET_PRIORITY.get(tag, []):
            if did in datasets and did not in added_ds:
                chart_specs.append({'dataset_id': did,
                                    'col_span': 6 if 'heatmap' not in did else 12})
                added_ds.add(did)
                # Для одного тега берём только первый подходящий (если не distribution)
                if tag not in ('distribution', 'category'):
                    break

    # ---------- Выбор таблиц ----------
    table_specs = []
    added_tb = set()
    for tag in tags:
        for tid in TAG_TABLE_PRIORITY.get(tag, []):
            if tid in tables and tid not in added_tb:
                span = 12 if tid in ('missing_summary', 'incomplete_rows') else 6
                table_specs.append({'dataset_id': tid, 'col_span': span})
                added_tb.add(tid)

    # ---------- Full table / фильтры ----------
    show_full_table = ('таблиц' in b or 'детальн' in b or 'список' in b
                       or 'мониторинг' in b) and 'без таблиц' not in b
    if 'без детализ' in b or 'без таблиц' in b:
        show_full_table = False

    show_filters = 'фильтр' in b or 'отфильтр' in b or 'с фильтр' in b
    if 'без фильтр' in b or 'мониторинг' in b:
        show_filters = False

    # ---------- Fallback ----------
    # Если по тегам ничего не нашли — «полный» режим (все доступные датасеты/метрики/таблицы)
    if not chart_specs and not table_specs and len(kpi_ids) <= 1:
        chart_specs = [{'dataset_id': did, 'col_span': 12 if 'heatmap' in did else 6}
                       for did in datasets]
        for mid in metrics:
            _add_if(mid)
        table_specs = [{'dataset_id': tid, 'col_span': 12 if tid in ('missing_summary', 'incomplete_rows') else 6}
                       for tid in tables]
        show_full_table = True

    # Ограничение по количеству (чтобы не перегружать дашборд)
    chart_specs = chart_specs[:6]
    table_specs = table_specs[:4]
    kpi_ids = kpi_ids[:10]

    # ---------- Pre-filters (период) ----------
    pre_filters = []
    period = _extract_period(b)
    if period and meta.get('date_col'):
        pre_filters.append((meta['date_col'], '>=', period[0]))
        pre_filters.append((meta['date_col'], '<', period[1]))

    return {
        'title': title,
        'subtitle': subtitle,
        'kpi_ids': kpi_ids,
        'chart_specs': chart_specs,
        'table_specs': table_specs,
        'show_full_table': show_full_table,
        'show_filters': show_filters,
        'pre_filters': pre_filters,
    }


def load_brief(path: str = 'instructions/brief.md') -> str:
    if not path or not os.path.exists(path):
        return ''
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()
