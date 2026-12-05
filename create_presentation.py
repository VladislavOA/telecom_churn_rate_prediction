"""Generate the six-slide project defense deck."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUTPUT = Path("presentation.pptx")
WIDTH, HEIGHT = 13.333, 7.5
NAVY = RGBColor(0x00, 0x3B, 0x71)
BLUE = RGBColor(0x16, 0x70, 0xA8)
GOLD = RGBColor(0xF5, 0xA6, 0x23)
INK = RGBColor(0x1B, 0x2B, 0x3A)
MUTED = RGBColor(0x5D, 0x6B, 0x78)
PALE = RGBColor(0xF2, 0xF6, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1F, 0x8A, 0x70)


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False,
             align=PP_ALIGN.LEFT, font="Aptos"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.02)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.text = text
    paragraph.font.name = font
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_panel(slide, x, y, w, h, fill=PALE, accent=BLUE):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = fill
    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y + 0.08),
        Inches(0.07),
        Inches(h - 0.16),
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.color.rgb = accent
    return shape


def add_header(slide, title, number):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    add_text(slide, title, 0.65, 0.38, 11.9, 0.55, 27, NAVY, True)
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.68), Inches(1.05), Inches(0.75), Inches(0.06)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = GOLD
    rule.line.color.rgb = GOLD
    add_text(
        slide,
        f"BIG DATA ANALYTICS  ·  ПРОЕКТ ПО ПРОГНОЗИРОВАНИЮ ОТТОКА     {number:02d} / 06",
        0.68,
        7.12,
        12.0,
        0.2,
        9,
        MUTED,
    )


def add_bullets(slide, items, x, y, w, h, size=17, color=INK, gap=11):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"•  {item}"
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        paragraph.space_after = Pt(gap)
    return box


def add_card(slide, x, y, w, h, title, body, accent=BLUE, title_size=17,
             body_size=13):
    add_panel(slide, x, y, w, h, PALE, accent)
    add_text(slide, title, x + 0.22, y + 0.15, w - 0.4, 0.42, title_size, NAVY, True)
    add_text(slide, body, x + 0.22, y + 0.62, w - 0.42, h - 0.78, body_size, INK)


def build_deck():
    deck = Presentation()
    deck.slide_width = Inches(WIDTH)
    deck.slide_height = Inches(HEIGHT)
    deck.core_properties.title = "Прогнозирование оттока телеком-абонентов"
    deck.core_properties.subject = "Защита проекта Big Data Analytics"
    blank = deck.slide_layouts[6]

    slide = deck.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    band = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(9.55), Inches(0), Inches(3.783), Inches(7.5)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = BLUE
    band.line.color.rgb = BLUE
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.1), Inches(0.12), Inches(1.05)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = GOLD
    accent.line.color.rgb = GOLD
    add_text(slide, "BIG DATA ANALYTICS  ·  ЗАЩИТА ПРОЕКТА", 1.15, 0.75, 7.8, 0.45, 14, WHITE, True)
    add_text(slide, "Прогнозирование\nоттока телеком-\nабонентов", 1.12, 1.65, 8.0, 2.45, 34, WHITE, True)
    add_text(
        slide,
        "От аналитической витрины к воспроизводимому ML-конвейеру",
        1.17,
        4.45,
        7.9,
        0.8,
        20,
        RGBColor(0xD9, 0xE8, 0xF5),
    )
    add_text(slide, "DVC  ·  MLflow  ·  Docker  ·  CI/CD", 1.17, 5.78, 7.9, 0.45, 15, GOLD, True)
    add_text(slide, "Итоговый проект", 10.02, 5.82, 2.7, 0.4, 17, WHITE, True)
    add_text(slide, "2026", 10.02, 6.27, 2.5, 0.4, 14, RGBColor(0xD9, 0xE8, 0xF5))
    add_text(slide, "01 / 06", 11.77, 7.1, 0.95, 0.2, 9, WHITE, align=PP_ALIGN.RIGHT)

    slide = deck.slides.add_slide(blank)
    add_header(slide, "Проблема и задача", 2)
    add_text(
        slide,
        "Отток сокращает выручку и повышает стоимость привлечения заменяющих клиентов. "
        "Цель — заранее ранжировать абонентов по риску и поддержать адресные кампании удержания.",
        0.82,
        1.45,
        11.55,
        1.1,
        20,
        INK,
    )
    add_card(slide, 0.85, 3.05, 3.65, 1.75, "200 тыс.", "абонентских меток в churn truth", BLUE, 24, 15)
    add_card(slide, 4.83, 3.05, 3.65, 1.75, "≈10,35%", "доля оттока в размеченной выборке", GOLD, 24, 15)
    add_card(slide, 8.81, 3.05, 3.65, 1.75, "4 источника", "CDR, обращения, телеметрия и целевая метка", GREEN, 22, 14)
    add_text(
        slide,
        "Постановка: бинарная классификация churned ∈ {0, 1}; выход модели — вероятность оттока, "
        "а рабочий порог выбирается по стоимости ошибок на validation.",
        0.9,
        5.45,
        11.4,
        0.9,
        17,
        NAVY,
        True,
    )

    slide = deck.slides.add_slide(blank)
    add_header(slide, "Архитектура решения и стек", 3)
    stages = [
        ("Источники", "CDR · Tickets\nTelemetry · churn truth"),
        ("ETL + gates", "Агрегации\nPandera schema"),
        ("Подготовка", "Split 60 / 20 / 20\nScaler только на Train"),
        ("Модель", "LightGBM\nseed = 42"),
        ("Результат", "Метрики + артефакты\nMLflow / SQLite"),
    ]
    x_values = [0.72, 3.23, 5.74, 8.25, 10.76]
    for index, (title, body) in enumerate(stages):
        add_panel(slide, x_values[index], 1.55, 1.85, 1.55, PALE, GOLD if index == 4 else BLUE)
        add_text(slide, title, x_values[index] + 0.13, 1.76, 1.6, 0.4, 15, NAVY, True, PP_ALIGN.CENTER)
        add_text(slide, body, x_values[index] + 0.1, 2.2, 1.65, 0.65, 11, INK, align=PP_ALIGN.CENTER)
        if index < len(stages) - 1:
            add_text(slide, "→", x_values[index] + 1.9, 2.0, 0.48, 0.45, 22, GOLD, True, PP_ALIGN.CENTER)
    add_card(
        slide,
        0.82,
        3.65,
        5.55,
        1.65,
        "Инженерный стек",
        "Python · pandas · scikit-learn · LightGBM · Pandera · MLflow · DVC · Docker",
        BLUE,
    )
    add_card(
        slide,
        6.78,
        3.65,
        5.55,
        1.65,
        "Поставка",
        "GitHub Actions: pytest + Docker build · Compose: pipeline + PostgreSQL + Metabase",
        GOLD,
    )
    add_text(
        slide,
        "Российские варианты для проверки требований и размещения: Yandex Cloud / DataSphere, "
        "VK Cloud ML Platform и S3-совместимое объектное хранилище. Совместимость и доступность "
        "для конкретного контура требуют отдельной проверки.",
        0.88,
        5.72,
        11.55,
        0.8,
        13,
        MUTED,
    )

    slide = deck.slides.add_slide(blank)
    add_header(slide, "Демонстрация и результаты", 4)
    metrics = [
        ("ROC-AUC", "0,9791", BLUE),
        ("PR-AUC", "0,8804", GOLD),
        ("F1 @ 0,5", "0,7994", GREEN),
        ("Recall @ 0,1", "0,9319", BLUE),
    ]
    for index, (label, value, accent_color) in enumerate(metrics):
        x = 0.8 + index * 3.12
        add_panel(slide, x, 1.5, 2.75, 1.38, PALE, accent_color)
        add_text(slide, value, x + 0.15, 1.7, 2.45, 0.55, 28, NAVY, True, PP_ALIGN.CENTER)
        add_text(slide, label, x + 0.15, 2.3, 2.45, 0.3, 13, MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, "Оценка стоимости ошибок на Test", 0.93, 3.35, 5.4, 0.42, 18, NAVY, True)
    add_text(slide, "Порог 0,5", 0.95, 4.05, 1.35, 0.35, 14, INK, True)
    add_panel(slide, 2.35, 4.08, 4.2, 0.28, RGBColor(0xE6, 0xEC, 0xF2), MUTED)
    add_panel(slide, 2.35, 4.08, 4.2, 0.28, BLUE, BLUE)
    add_text(slide, "4,92 млн ₽", 6.72, 3.98, 1.55, 0.45, 15, NAVY, True)
    add_text(slide, "Порог 0,1", 0.95, 4.82, 1.35, 0.35, 14, INK, True)
    add_panel(slide, 2.35, 4.85, 4.2, 0.28, RGBColor(0xE6, 0xEC, 0xF2), MUTED)
    add_panel(slide, 2.35, 4.85, 2.39, 0.28, GOLD, GOLD)
    add_text(slide, "2,81 млн ₽", 6.72, 4.75, 1.55, 0.45, 15, NAVY, True)
    add_panel(slide, 8.7, 3.3, 3.65, 2.05, PALE, GREEN)
    add_text(slide, "Фрагмент конвейера", 8.94, 3.48, 3.1, 0.4, 16, NAVY, True)
    add_text(
        slide,
        "check_quality_gates(df)\npreprocess(df, config)\ntrain_model(X_train, y_train, config)\nevaluate(...) → save_artifacts(...)",
        8.95,
        3.98,
        3.05,
        1.1,
        12,
        INK,
        font="Consolas",
    )
    add_text(
        slide,
        "Порог 0,1 выбран на validation; стоимость на test — последующая оценка, не подбор по тестовой разметке.",
        0.95,
        5.75,
        11.3,
        0.55,
        13,
        MUTED,
    )

    slide = deck.slides.add_slide(blank)
    add_header(slide, "Надёжность и эксплуатация", 5)
    add_card(slide, 0.83, 1.48, 5.62, 1.35, "Тесты и quality gates", "7 pytest-тестов · схема данных · защита от утечки и некорректных значений", BLUE, 16, 13)
    add_card(slide, 6.78, 1.48, 5.62, 1.35, "Восстановление", "Повтор I/O-чтения при временной ошибке: 1 → 2 сек; после лимита ошибка пробрасывается", GOLD, 16, 13)
    add_card(slide, 0.83, 3.15, 5.62, 1.35, "Версионирование", "Git хранит код и DVC pointers; MLflow фиксирует параметры, метрики и metrics.json", GREEN, 16, 13)
    add_card(slide, 6.78, 3.15, 5.62, 1.35, "CI/CD и сервисы", "GitHub Actions: тесты + сборка образа; Compose: pipeline, PostgreSQL, Metabase", BLUE, 16, 13)
    add_text(
        slide,
        "DVC-файлы датасета созданы. Для обмена данными между участниками нужен общий remote и локально настроенные credentials; "
        "секреты не помещаются в репозиторий.",
        0.92,
        5.15,
        11.4,
        0.9,
        15,
        NAVY,
        True,
    )

    slide = deck.slides.add_slide(blank)
    add_header(slide, "Ограничения и выводы", 6)
    add_card(
        slide,
        0.85,
        1.5,
        5.55,
        3.55,
        "Ограничения",
        "• Метрики отражают один зафиксированный срез данных.\n"
        "• Стоимость ошибок — оценка по заданным cost_fp / cost_fn.\n"
        "• MLflow SQLite и локальный DVC-кэш рассчитаны на учебный запуск.\n"
        "• Metabase требует отдельного подключения источника данных.\n"
        "• Общий DVC remote и официальный мастер-слайд РТК ИТ не предоставлены.",
        GOLD,
        17,
        14,
    )
    add_card(
        slide,
        6.83,
        1.5,
        5.55,
        3.55,
        "Следующие шаги",
        "• Подключить согласованное удалённое DVC-хранилище.\n"
        "• Перенести tracking на управляемый PostgreSQL / Model Registry.\n"
        "• Добавить мониторинг дрейфа и регулярную переоценку.\n"
        "• Проверить порог на бизнес-эксперименте удержания.",
        BLUE,
        17,
        14,
    )
    add_text(
        slide,
        "Итог: воспроизводимый конвейер объединяет обработку данных, контроль качества, обучение, оценку и публикацию артефактов.",
        1.05,
        5.65,
        11.2,
        0.65,
        17,
        NAVY,
        True,
        PP_ALIGN.CENTER,
    )

    deck.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(f"Создано: {build_deck()}")
