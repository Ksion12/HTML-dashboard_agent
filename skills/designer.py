CATEGORY_COLORS = [
    '#0d6efd', '#198754', '#6f42c1', '#fd7e14',
    '#20c997', '#e83e8c', '#6610f2', '#ffc107',
]
PRIMARY   = '#0d6efd'
POSITIVE  = '#198754'
NEGATIVE  = '#dc3545'
WARNING   = '#ffc107'


def design(analysis: dict, plan: dict) -> dict:
    datasets = analysis.get('datasets', {})

    # --- Реестр категорий: собираем все labels из датасетов с color_mode='category'
    categories = set()
    for ds in datasets.values():
        if ds.get('color_mode') == 'category':
            for lbl in ds.get('labels', []):
                categories.add(str(lbl))
            for s in ds.get('series', []) or []:
                categories.add(str(s.get('name', '')))

    category_palette = {}
    for i, cat in enumerate(sorted(categories)):
        category_palette[cat] = CATEGORY_COLORS[i % len(CATEGORY_COLORS)]

    # --- KPI semantic
    kpi_colors = {}
    metrics = analysis.get('metrics', {})
    for kid in plan.get('kpi_ids', []):
        m = metrics.get(kid, {})
        sem = m.get('semantic')
        if sem == 'positive':
            kpi_colors[kid] = POSITIVE
        elif sem == 'negative':
            kpi_colors[kid] = NEGATIVE
        elif sem == 'warning':
            kpi_colors[kid] = WARNING

    return {
        'primary': PRIMARY,
        'neutral': {
            'bg': '#f8f9fa', 'card': '#ffffff',
            'text': '#212529', 'muted': '#6c757d',
        },
        'semantic': {'positive': POSITIVE, 'negative': NEGATIVE, 'warning': WARNING},
        'category_palette': category_palette,
        'kpi_colors': kpi_colors,
    }
    
