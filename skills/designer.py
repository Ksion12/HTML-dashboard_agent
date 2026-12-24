"""
Навык «Дизайнер».

Отвечает за визуальную систему дашборда:
- базовую палитру (не радужную, но и не однотонную);
- реестр «категория → цвет» (единый для всех графиков/таблиц);
- семантические цвета для метрик (красный/зелёный);
- градиент для линейного индикатора в таблице;
- цветовые правила для Chart.js (line/bar/doughnut).

Возвращает словарь palette, который передаётся в шаблон:
- шаблон использует его для CSS-переменных;
- JS использует для dataset backgroundColor/borderColor.
"""

from __future__ import annotations


# ============================================================
# Базовые палитры
# ============================================================

# Основные акценты (6 цветов) — используются для категорий
CATEGORY_COLORS = [
    '#0d6efd',  # primary blue
    '#198754',  # success green
    '#6f42c1',  # purple
    '#fd7e14',  # orange
    '#20c997',  # teal
    '#e83e8c',  # pink
    '#6610f2',  # indigo
    '#ffc107',  # amber
]

# Основной цвет дашборда (акцент для «главных» метрик)
PRIMARY = '#0d6efd'

# Нейтральные
NEUTRAL_BG = '#f8f9fa'
NEUTRAL_CARD = '#ffffff'
NEUTRAL_TEXT = '#212529'
NEUTRAL_MUTED = '#6c757d'

# Семантика метрик
POSITIVE = '#198754'   # зелёный — хорошо
NEGATIVE = '#dc3545'   # красный — плохо
WARNING = '#ffc107'    # жёлтый — промежуточное

# Градиент линейного индикатора
DATA_BAR_GRADIENT = {
    'negative': NEGATIVE,
    'middle': WARNING,
    'positive': POSITIVE,
}

# Семантические подсказки по именам метрик
NEGATIVE_NAME_HINTS = (
    'убыт', 'потер', 'убыточ', 'ошибк', 'аномал', 'отрицат',
    'брак', 'возврат', 'долг', 'просроч', 'штраф', 'негатив',
    'loss', 'error', 'negative', 'anomaly', 'defect', 'return',
)
POSITIVE_NAME_HINTS = (
    'выручк', 'прибыл', 'доход', 'рост', 'марж', 'прирост',
    'revenue', 'profit', 'income', 'growth', 'margin',
)
WARNING_NAME_HINTS = (
    'риск', 'предупрежд', 'warn', 'risk', 'pending', 'ожида',
)


# ============================================================
# Реестр «категория → цвет»
# ============================================================

def build_category_palette(category_values: list[str]) -> dict:
    """
    Строит единый реестр: каждой категории присваивает цвет.
    Первые 8 категорий — уникальные цвета. Дальше — по кругу.
    """
    palette = {}
    for i, cat in enumerate(category_values):
        palette[str(cat)] = CATEGORY_COLORS[i % len(CATEGORY_COLORS)]
    return palette


# ============================================================
# Семантика для KPI
# ============================================================

def _kpi_semantic(name: str, value) -> str | None:
    """
    Возвращает цвет для KPI-значения или None, если это «нейтральная» метрика.
    """
    n = str(name).lower()
    for h in NEGATIVE_NAME_HINTS:
        if h in n:
            return NEGATIVE
    for h in POSITIVE_NAME_HINTS:
        if h in n:
            return POSITIVE
    for h in WARNING_NAME_HINTS:
        if h in n:
            return WARNING
    # Если имя не подсказывает — смотрим на знак значения
    try:
        v = float(str(value).replace(' ', '').replace(',', '.').replace('—', 'nan'))
        if v > 0 and any(k in n for k in ('сумм', 'выручк', 'прибыл', 'total', 'sum')):
            return POSITIVE
        if v < 0 and any(k in n for k in ('сумм', 'выручк', 'прибыл', 'total', 'sum')):
            return NEGATIVE
    except Exception:
        pass
    return None


# ============================================================
# Главная функция: собирает полную палитру
# ============================================================

def design(analysis: dict, plan: dict) -> dict:
    """
    На основе анализа и плана строит палитру.
    Возвращает dict:
    {
      'primary': '#0d6efd',
      'neutral': {...},
      'semantic': {'positive': ..., 'negative': ..., 'warning': ...},
      'category_palette': {cat: color},
      'data_bar_gradient': {...},
      'kpi_colors': {kpi_id: color or None},
      'chart_colors': {
          'line': {...},
          'bar_metric': ...,
          'bar_category': 'category_palette',
          'pie': 'category_palette',
      }
    }
    """
    # 1. Собираем все категориальные значения из данных
    cat_col = analysis.get('meta', {}).get('cat_col')
    category_values = []
    if cat_col:
        # Из pie-графика проще всего взять полный список категорий
        pie = analysis.get('pie_chart')
        if pie and pie.get('labels'):
            category_values = [str(x) for x in pie['labels']]
        # Добавим категории из bar-chart, если они другие
        bar = analysis.get('bar_chart')
        if bar and bar.get('labels'):
            for x in bar['labels']:
                s = str(x)
                if s not in category_values:
                    category_values.append(s)

    category_palette = build_category_palette(category_values)

    # 2. Семантика KPI
    kpi_colors = {}
    for kpi in plan.get('kpis', []):
        kpi_colors[kpi['id']] = _kpi_semantic(kpi.get('title', ''), kpi.get('val', ''))

    # 3. Цвет для графиков
    chart_colors = {}

    for chart in plan.get('charts', []):
        cid = chart.get('id', '')
        ctype = chart.get('type', '')

        if ctype == 'doughnut' or cid.startswith('pie_'):
            # Категории → палитра
            chart_colors[cid] = {
                'type': 'category_palette',
                'colors': [category_palette.get(str(lbl), CATEGORY_COLORS[i % len(CATEGORY_COLORS)])
                           for i, lbl in enumerate(chart.get('labels', []))],
            }
        elif ctype == 'bar' and (cid.startswith('bar_category')):
            # Столбцы по категориям → цвет категории
            chart_colors[cid] = {
                'type': 'category_palette',
                'colors': [category_palette.get(str(lbl), CATEGORY_COLORS[i % len(CATEGORY_COLORS)])
                           for i, lbl in enumerate(chart.get('labels', []))],
            }
        elif ctype == 'bar' and cid.startswith('hist'):
            # Гистограмма — нейтральный primary
            chart_colors[cid] = {'type': 'primary', 'color': PRIMARY}
        elif ctype == 'bar' and cid == 'bar_age_group':
            # Возрастные группы — палитра категорий (каждая группа = категория)
            chart_colors[cid] = {
                'type': 'category_palette',
                'colors': [category_palette.get(str(lbl), CATEGORY_COLORS[i % len(CATEGORY_COLORS)])
                           for i, lbl in enumerate(chart.get('labels', []))],
            }
        elif ctype == 'bar' and cid == 'bar_gender_payment':
            # Мультисерия: цвет по полу (категория)
            # labels будет в JS, но для серий используем палитру по полу
            series_col = analysis.get('meta', {}).get('gender_col')
            series_vals = []
            if series_col and analysis.get('raw_data'):
                series_vals = sorted({str(r.get(series_col)) for r in analysis['raw_data'] if r.get(series_col)})
            chart_colors[cid] = {
                'type': 'category_palette',
                'series': {sv: category_palette.get(sv, CATEGORY_COLORS[i % len(CATEGORY_COLORS)])
                           for i, sv in enumerate(series_vals)},
            }
        elif ctype == 'line':
            # Линейный график — primary
            chart_colors[cid] = {'type': 'primary', 'color': PRIMARY}
        else:
            chart_colors[cid] = {'type': 'primary', 'color': PRIMARY}

    # 4. Итог
    return {
        'primary': PRIMARY,
        'neutral': {
            'bg': NEUTRAL_BG,
            'card': NEUTRAL_CARD,
            'text': NEUTRAL_TEXT,
            'muted': NEUTRAL_MUTED,
        },
        'semantic': {
            'positive': POSITIVE,
            'negative': NEGATIVE,
            'warning': WARNING,
        },
        'category_palette': category_palette,
        'data_bar_gradient': DATA_BAR_GRADIENT,
        'kpi_colors': kpi_colors,
        'chart_colors': chart_colors,
    }