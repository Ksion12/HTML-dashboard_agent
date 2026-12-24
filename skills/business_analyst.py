"""
Навык «Бизнес-аналитик» (расширенный).

Читает ТЗ (текст запроса), анализирует полный набор метрик из auto_analyzer
и формирует план дашборда:
- какие KPI показать;
- какие графики построить;
- какие фильтры применить;
- какие предварительные фильтры данных (например, исключить аномалии);
- какие таблицы-списки вывести.
"""

from __future__ import annotations
import re
import os

# ---------- Ключевые слова ----------

KEYWORDS = {
    'revenue':   ['выручк', 'оборот', 'total', 'revenue', 'amount', 'сумм'],
    'orders':    ['заказ', 'order', 'транзакц', 'покуп'],
    'avg_check': ['средн', 'average', 'avg', 'средний чек', 'среднему чеку'],
    'category':  ['категор', 'category', 'товар', 'product'],
    'gender':    ['пол', 'gender', 'sex', 'мужчин', 'женщин'],
    'age':       ['возраст', 'age', 'возрастн'],
    'age_group': ['возрастн', 'age group', 'групп'],
    'payment':   ['оплат', 'payment', 'pay', 'способ'],
    'time':      ['динамик', 'тренд', 'период', 'по месяц', 'месяц', 'time'],
    'duplicates':['дубликат', 'повтор', 'duplicate'],
    'negative':  ['отрицательн', 'negative', 'минус'],
    'invalid':   ['invalid', 'некоррект', 'ошибк', 'баг', 'текст', 'вместо цифр'],
    'home':      ['home decor', 'furniture', 'мебел', 'дом'],
    'electronics':['электрон', 'electronics'],
    'top':       ['лидер', 'топ', 'top', 'наибольш', 'част'],
    'anomaly':   ['аномал', 'выброс', 'выброс', 'отрицательн', 'текст'],
    'compact':   ['компакт', 'кратк', 'минимал', 'одноминутн'],
    'full':      ['полн', 'подробн', 'детальн'],
    'exclude_age':['исключ', 'аномал', 'отрицательн', 'возраст'],
}


def _norm(s): return str(s).lower().strip()
def _has(text, kw_list): return any(k in text for k in kw_list)
def _extract_period(text):
    """Ищет период в формате 'с июля по август 2023' и возвращает (start_iso, end_iso)."""
    months = {
        'янв': 1, 'фев': 2, 'мар': 3, 'апр': 4, 'май': 5, 'июн': 6,
        'июл': 7, 'авг': 8, 'сен': 9, 'окт': 10, 'ноя': 11, 'дек': 12,
    }
    m = re.search(r'с\s+([а-я]+)\s+по\s+([а-я]+)\s+(\d{4})', text)
    if not m:
        return None
    m1, m2, year = m.group(1), m.group(2), int(m.group(3))
    start_month = next((v for k, v in months.items() if m1.startswith(k)), None)
    end_month = next((v for k, v in months.items() if m2.startswith(k)), None)
    if not start_month or not end_month:
        return None
    start = f'{year}-{start_month:02d}-01'
    # последний день месяца: берём 1-е число следующего месяца - 1 день
    if end_month == 12:
        end = f'{year}-12-31'
    else:
        end = f'{year}-{end_month + 1:02d}-01'
    return start, end


def _pick_primary_metric(columns, brief, numeric_cols):
    b = _norm(brief)
    for col in numeric_cols:
        if _norm(col) in b:
            return col
    for kw in ('total', 'amount', 'revenue', 'profit', 'sum', 'выруч', 'сумм', 'price', 'цен'):
        for col in numeric_cols:
            if kw in _norm(col):
                return col
    return numeric_cols[0] if numeric_cols else None


def analyze_brief(brief_text: str, analysis: dict, df_columns: list[str]) -> dict:
    """
    План дашборда по ТЗ.
    Возвращает dict с секциями:
    - kpis, charts, show_table, show_filters
    - pre_filters: [(col, op, value)] — предварительные фильтры к данным
    - tables: список описаний таблиц-списков (для контролёра)
    - cross_tables: список cross-таблиц (пол×возраст, пол×оплата и т.п.)
    - period: (start, end) или None
    - title, subtitle
    """
    b = _norm(brief_text or '')
    compact = _has(b, KEYWORDS['compact'])
    full = _has(b, KEYWORDS['full'])
    numeric_cols = analysis.get('meta', {}).get('all_numeric_cols', [])
    date_col = analysis.get('meta', {}).get('date_col')
    cat_col = analysis.get('meta', {}).get('cat_col')
    primary = _pick_primary_metric(df_columns, brief_text or '', numeric_cols)

    plan = {
        'kpis': [],
        'charts': [],
        'show_table': False,
        'show_filters': False,
        'pre_filters': [],
        'tables': [],
        'cross_tables': [],
        'period': _extract_period(b),
        'title': 'Аналитический дашборд',
        'subtitle': '',
        'primary_metric': primary,
    }

    # ---------- Определяем тип запроса ----------
    is_diagnostic = (
        _has(b, KEYWORDS['duplicates']) or
        _has(b, KEYWORDS['negative']) or
        _has(b, KEYWORDS['invalid'])
    )
    is_marketing = (
        _has(b, KEYWORDS['gender']) and
        (_has(b, KEYWORDS['age']) or _has(b, KEYWORDS['payment']))
    )
    is_commercial = (
        _has(b, KEYWORDS['category']) and
        (_has(b, KEYWORDS['revenue']) or _has(b, KEYWORDS['orders']) or _has(b, KEYWORDS['avg_check']))
    )

    # ---------- Заголовок ----------
    if is_diagnostic:
        plan['title'] = 'Диагностика качества данных'
        plan['subtitle'] = 'Проверка целостности и корректности данных'
    elif is_marketing:
        plan['title'] = 'Профиль покупателя'
        plan['subtitle'] = 'Распределение по полу, возрасту и способам оплаты'
    elif is_commercial:
        plan['title'] = 'Продажи по категориям'
        plan['subtitle'] = 'Лидеры по объёму и среднему чеку'

    # ---------- Период ----------
    if plan['period']:
        start, end = plan['period']
        plan['pre_filters'].append((date_col, '>=', start))
        plan['pre_filters'].append((date_col, '<', end))

    # ---------- Диагностический запрос ----------
    if is_diagnostic:
        plan['kpis'] = [
            {'id': 'total_rows', 'title': 'Всего записей', 'val': f'{analysis["meta"].get("row_count", "—")}'},
        ]
        plan['kpis'].append({'id': 'duplicates', 'title': 'Полных дубликатов', 'val': '—'})
        plan['kpis'].append({'id': 'negative_prices', 'title': 'Отрицательных Price', 'val': '—'})
        plan['kpis'].append({'id': 'negative_total', 'title': 'Отрицательных Total', 'val': '—'})
        plan['kpis'].append({'id': 'invalid_dates', 'title': 'Невалидных дат', 'val': '—'})
        plan['kpis'].append({'id': 'text_quantity', 'title': 'Текст в Quantity', 'val': '—'})

        # Таблицы-списки
        plan['tables'] = [
            {'id': 'invalid_dates_table', 'title': 'Заказы с невалидной датой',
             'cols': ['Order_ID', 'Order_Date', 'Customer_Name', 'Product_Category']},
            {'id': 'text_quantity_table', 'title': 'Заказы с текстом в Quantity',
             'cols': ['Order_ID', 'Quantity', 'Customer_Name', 'Product_Category']},
        ]
        plan['show_table'] = True
        plan['show_filters'] = True

    # ---------- Маркетинговый запрос ----------
    elif is_marketing:
        plan['kpis'] = [
            {'id': 'total_rows', 'title': 'Всего покупателей', 'val': '—'},
        ]
        # Возрастные группы — преф-фильтр аномалий
        plan['pre_filters'].append(('Age', '>=', 0))
        plan['pre_filters'].append(('Age', '<=', 120))

        # Графики: пол (pie), возрастные группы (bar), пол×оплата (cross-table)
        if analysis.get('pie_chart'):
            plan['charts'].append({
                'id': 'pie_gender', 'type': 'doughnut',
                'title': 'Распределение по полу',
                'labels': [], 'data_points': [],
                'group_by': 'Gender', 'metric': 'count',
            })
        plan['charts'].append({
            'id': 'bar_age_group', 'type': 'bar',
            'title': 'Возрастные группы',
            'labels': [], 'data_points': [],
            'group_by': 'age_group', 'metric': 'count',
        })
        plan['charts'].append({
            'id': 'bar_gender_payment', 'type': 'bar',
            'title': 'Способы оплаты по полу',
            'labels': [], 'data_points': [],
            'group_by': 'Payment_Mode', 'metric': 'count',
            'series': 'Gender',
        })
        plan['tables'] = []
        plan['show_table'] = False
        plan['show_filters'] = True

    # ---------- Коммерческий запрос ----------
    elif is_commercial:
        plan['kpis'] = [
            {'id': 'sum_total', 'title': 'Общая выручка', 'val': '—'},
            {'id': 'total_rows', 'title': 'Количество заказов', 'val': '—'},
        ]
        # Bar по категориям — сумма
        plan['charts'].append({
            'id': 'bar_category_revenue', 'type': 'bar',
            'title': 'Выручка по категориям',
            'labels': [], 'data_points': [],
            'group_by': 'Product_Category', 'metric': 'sum', 'field': 'Total',
        })
        # Bar по категориям — средний чек
        plan['charts'].append({
            'id': 'bar_category_avg', 'type': 'bar',
            'title': 'Средний чек по категориям',
            'labels': [], 'data_points': [],
            'group_by': 'Product_Category', 'metric': 'mean', 'field': 'Total',
        })
        plan['show_table'] = False
        plan['show_filters'] = True

    # ---------- Общий / компактный запрос ----------
    else:
        if compact:
            plan['kpis'] = [k for k in analysis.get('kpis', [])
                            if k['id'] in ('sum_primary', 'total_rows')]
            if analysis.get('time_charts'):
                plan['charts'].extend(analysis['time_charts'][:1])
            plan['show_table'] = False
            plan['show_filters'] = False
        else:
            plan['kpis'] = analysis.get('kpis', [])
            if analysis.get('time_charts'):
                plan['charts'].extend(analysis['time_charts'])
            if analysis.get('bar_chart'):
                plan['charts'].append(analysis['bar_chart'])
            if analysis.get('pie_chart'):
                plan['charts'].append(analysis['pie_chart'])
            plan['show_table'] = True
            plan['show_filters'] = True

    # ---------- Итог ----------
    return plan


def load_brief(path: str = 'instructions/brief.md') -> str:
    if not path or not os.path.exists(path):
        return ''
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()
