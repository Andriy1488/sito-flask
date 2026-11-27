"""Multinomial Naive Bayes for short Ukrainian news texts (Lidstone smoothing)."""
import math
import re
from collections import Counter

EXAMPLES = {
    "Технології": [
        "Новий процесор для ноутбука прискорив обчислення і роботу з пам’яттю",
        "Розробники оновили програмне забезпечення та мобільний застосунок",
        "Штучний інтелект допомагає інженерам писати код і перевіряти програми",
        "Нейромережа розпізнає мову та навчається на відкритих даних",
        "Кібербезпека: фахівці тестують захист мереж і випускають оновлення",
        "Астрономи випробували космічний супутник і систему зв’язку",
        "Стартап створив нового робота та розробляє сенсори",
        "Хмарні сервери і чипи для навчання моделей ШІ",
        "ШІ автоматизує співбесіди, новий алгоритм оцінює відповіді",
        "Apple і Google представили смартфони, нові пристрої та операційні системи",
        "Кіберфахівці обговорили цифрові технології, захист даних і програмування",
        "Мовні моделі AI аналізують текст, а програмісти перевіряють точність відповідей",
    ],
    "Спорт": [
        "Футбольна команда відкрила рахунок у матчі чемпіонату",
        "Тенісистка виграла фінал турніру й набрала очки рейтингу",
        "Збірна з баскетболу оголосила склад на кваліфікаційні матчі",
        "Клуб посів першу сходинку турнірної таблиці футбольної ліги",
        "Боксер здобув перемогу у поєдинку за титул чемпіона",
        "Біатлоністи готуються до старту нового сезону Кубка світу",
        "Тренер збірної назвав суперників на чемпіонаті Європи",
        "Олімпійська чемпіонка виграла медаль у плаванні та побила рекорд",
        "Жіночий футбол: фінальний матч ліги зібрав повний стадіон",
        "Теніс: гравець переміг суперника у двох сетах і вийшов до фіналу",
        "Атлети змагалися в марафоні, волейболі та велоспорті",
        "Динамо і Шахтар зустрінуться в українському футбольному дербі УПЛ",
    ],
    "Економіка": [
        "Економісти оцінили інфляцію та курс гривні щодо долара",
        "Банк переглянув відсоткові ставки за депозитами і кредитами",
        "Бюджет передбачає вищі податки для бізнесу",
        "Ціни на продукти зросли, а купівельна спроможність знизилася",
        "Квартальний прибуток компанії підвищився завдяки експорту",
        "Підприємці залучили інвестиції та фінансування виробництва",
        "Нацбанк опублікував прогноз для української економіки",
        "Доходи населення, зарплати й вартість споживчого кошика",
        "Продаж акцій приніс інвесторам дохід на фондовій біржі",
        "Підприємства обговорюють мито, торгівлю та ціни на сировину",
        "Енергетичний ринок відреагував на зміну тарифів",
        "Економіка країни зростає через розвиток торгівлі та бізнесу",
    ],
    "Інше": [
        "Міська рада розглянула звернення мешканців району",
        "У музеї відкрили нову виставку творів мистецтва",
        "Синоптики прогнозують дощ та сильний вітер",
        "Парламент призначив дату наступних виборів",
        "Школярі взяли участь у конкурсі читців міської бібліотеки",
        "Уряд затвердив порядок призначення посадових осіб",
        "На фестивалі покажуть новий фільм українського режисера",
        "Дипломати зустрілися для обговорення перемовин",
        "Лікарня оголосила про відкриття нового відділення",
        "У центрі міста перекрили вулицю через ремонт дороги",
        "Поліція розслідує обставини дорожньої пригоди",
        "Волонтери організували благодійний концерт",
    ],
}
STOP = set("для через понад після перед про над або від та на до під без із це які що як у в і з за й".split())

def tokens(text):
    return [s for s in re.findall(r"[^\W_]+", text.casefold()) if s not in STOP and len(s) > 1]

def features(text):
    # Prefix features connect common Ukrainian inflectional endings.
    return [word[:5] for word in tokens(text)]

class NewsClassifier:
    def __init__(self, examples):
        self.counts = {label: Counter(word for line in lines for word in features(line))
                       for label, lines in examples.items()}
        self.vocab = set().union(*(counts.keys() for counts in self.counts.values()))
        self.total = {label: sum(counts.values()) for label, counts in self.counts.items()}
        n = sum(map(len, examples.values()))
        self.prior = {label: math.log(len(lines) / n) for label, lines in examples.items()}

    def predict(self, text):
        words = [word for word in features(text) if word in self.vocab]
        if not words:
            return "Інше", 0.0
        scores = {}
        for label, counts in self.counts.items():
            denominator = self.total[label] + 0.5 * len(self.vocab)
            scores[label] = self.prior[label] + sum(math.log((counts[w] + 0.5) / denominator) for w in words)
        best = max(scores, key=scores.get)
        probability = 1 / sum(math.exp(value - scores[best]) for value in scores.values())
        return (best if probability >= 0.48 else "Інше"), probability

MODEL = NewsClassifier(EXAMPLES)

def select(articles, topics):
    categories = {label.casefold(): label for label in EXAMPLES}
    selected = []
    for article in articles:
        text = article["title"] + " " + article["summary"]
        category, confidence = MODEL.predict(text)
        terms = set(features(text))
        matches = []
        for topic in topics:
            if topic in categories and category == categories[topic]:
                matches.append((topic, confidence))
            elif topic not in categories:
                query_words = set(features(topic))
                if query_words and query_words <= terms:
                    matches.append((topic, 1.0))
        if topics and not matches:
            continue
        row = dict(article, category=category, matched=[t for t, _ in matches])
        score = (len(matches), max((v for _, v in matches), default=0))
        selected.append((score, article["date"], row))
    selected.sort(key=lambda item: item[:2], reverse=True)
    return [item[2] for item in selected]

