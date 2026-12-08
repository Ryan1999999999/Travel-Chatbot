"""Module 4 (part 2) - find dates, periods and durations in a query (fr, en, msa, Tunisian Arabic/Arabizi).

    extract_dates("famma chambres f Hammamet men 10 l 15 juillet?", today=date(2026, 12, 5))
    -> [{"surface": "men 10 l 15 juillet", "type": "range", "start": "2027-07-10", "end": "2027-07-15"}]

Rule-based on purpose: no library understands Tunisian ("ghodwa", "nhar sebt", "lilet ras el 3am"),
and rules are transparent and testable. Types returned:
    date      one day                     ghodwa, demain, nhar sebt, 15 janvier
    range     a period with start and end men 10 l 15 juillet, el weekend, f juillet, fel sif, semaine prochaine
    duration  a length, no position       5 jours, nharin, lilten, jem3a (Tunisian: "a week")
    event     a named period, no fixed date ramadan (lunar calendar)
Dates in the past are moved to the next occurrence (asking about "juin" in December means next June).

Two Tunisian ambiguities handled explicitly:
    "jem3a"  = Friday after "nhar"/"yom" (nhar jem3a), otherwise "a week" (karhba jem3a = a car for a week)
    "chta"   = winter after "f"/"fel"/"fi" (f chta), otherwise rain (tsob chta = it rains) -> ignored

Try it:
    python -m src.dates "nheb karhba f Djerba men 10 l 15 juillet w ba3d ghodwa nchouf"
"""
import calendar
import re
from datetime import date, timedelta

from src.places import normalize

# ---------------------------------------------------------------- vocabulary (written normalized)
MONTHS = {
    1: ["janvier", "january", "jan", "janfi", "jenfi", "جانفي", "يناير"],
    2: ["fevrier", "february", "feb", "fivri", "fifri", "فيفري", "فبراير"],
    3: ["mars", "march", "مارس"],
    4: ["avril", "april", "afril", "افريل", "ابريل"],
    5: ["mai", "may", "ماي", "مايو"],
    6: ["juin", "june", "jwan", "جوان", "يونيو"],
    7: ["juillet", "july", "jwilya", "jouilia", "جويليه", "يوليو"],
    8: ["aout", "august", "اوت", "اغسطس"],
    9: ["septembre", "september", "sept", "sebtamber", "سبتمبر"],
    10: ["octobre", "october", "oct", "اكتوبر"],
    11: ["novembre", "november", "nov", "نوفمبر"],
    12: ["decembre", "december", "dec", "ديسمبر"],
}
WEEKDAYS = {  # Monday = 0
    0: ["lundi", "monday", "thnin", "lithnin", "el ithnin", "الاثنين", "الاتنين"],
    1: ["mardi", "tuesday", "tletha", "ttlatha", "الثلاثاء", "الثلاثا"],
    2: ["mercredi", "wednesday", "larb3a", "lerb3a", "arb3a", "الاربعاء", "الاربعا"],
    3: ["jeudi", "thursday", "lkhmis", "khmis", "el khmis", "الخميس"],
    4: ["vendredi", "friday", "nhar jem3a", "nhar jom3a", "yom jem3a", "نهار الجمعه", "يوم الجمعه"],
    5: ["samedi", "saturday", "sebt", "essebt", "el sebt", "السبت"],
    6: ["dimanche", "sunday", "a7ad", "l7ad", "el a7ad", "ahad", "lhad", "el had", "الاحد"],
}
TODAY = ["aujourd hui", "today", "lyoum", "el youm", "elyoum", "ilyoum", "lyouma", "lyum", "اليوم", "ليوم"]
TOMORROW = ["demain", "tomorrow", "ghodwa", "ghodwe", "ghodoua", "غدوه", "غدا", "بكره"]
AFTER_TOMORROW = ["apres demain", "day after tomorrow", "ba3d ghodwa", "baad ghodwa", "ba3d ghodwe",
                  "بعد غدوه", "بعد غد"]
WEEKEND = ["week end", "weekend", "wikand", "ويكاند", "نهايه الاسبوع"]
NEXT = r"(?:prochaine|prochain|next|el jeya|el jey|ejjeya|ejjey|jeya|jey|jay|الجايه|الجاي|القادمه|القادم|المقبل)"
THIS = r"(?:ce|cette|this|hedha|hedhi|hedhy|هذا|هذه|هاذا|هاذي)"
SEASONS = {  # (first month, last month)
    "summer": ((6, 8), ["en ete", "l ete", "cet ete", "pendant l ete", "summer", "sif", "essif", "el sif", "fel sif",
                        "الصيف"]),  # bare "ete" is also "been" (j'ai ete)
    "autumn": ((9, 11), ["automne", "autumn", "khrif", "el khrif", "الخريف"]),
    "spring": ((3, 5), ["printemps", "spring", "rbi3", "rabi3", "الربيع"]),
}
WINTER_WORDS = ["hiver", "winter", "الشتاء", "الشتا"]               # always winter
WINTER_DIALECT = r"(?:f|fel|fi|fil|في) (?:el |l)?(?:chta|chte|chita|شتاء|الشتاء|الشتا)"  # "f chta" = in winter
NEW_YEAR = ["ras el 3am", "lilet ras el 3am", "nouvel an", "reveillon", "new year", "new year s eve", "راس العام"]
RAMADAN = ["ramadan", "ramdhan", "ramadhan", "رمضان"]
DURATION_UNITS = {
    1: ["jour", "jours", "day", "days", "nhar", "iyem", "ayem", "ايام", "يوم"],
    7: ["semaine", "semaines", "week", "weeks", "jem3a", "jm3at", "اسبوع", "اسابيع"],
    "night": ["nuit", "nuits", "night", "nights", "lila", "lyeli", "ليله", "ليالي"],
}
DURATION_WORDS = {"nharin": 2, "yomin": 2, "lilten": 2, "liltin": 2, "jem3tin": 14, "يومين": 2, "ليلتين": 2,
                  "jem3a": 7, "اسبوع": 7, "semaine": 7, "week": 7}


def _core(words) -> str:
    ws = sorted({normalize(w) for w in words}, key=len, reverse=True)
    return "(?:" + "|".join(re.escape(w) for w in ws) + ")"


def _alt(words) -> str:
    """Regex alternative of normalized words, longest first, on word boundaries."""
    return r"(?<!\w)" + _core(words) + r"(?!\w)"


MONTH_RE = {m: _alt(ws) for m, ws in MONTHS.items()}
MONTH_ALONE_SKIP = {"may", "jan", "feb", "oct", "nov", "dec", "sept", "march"}  # only valid with a day number
ANY_MONTH = "(?:" + "|".join(f"(?P<m{m}>{r})" for m, r in MONTH_RE.items()) + ")"
DAY = r"(?P<d>[0-3]?\d)(?:er|st|nd|rd|th)?"
ANY_MONTH_PLAIN = "(?:" + "|".join(MONTH_RE.values()) + ")"
UNTIL = r"(?:au|a|to|l|ila|il|7ata|7atta|hatta|hata|until|till|jusqu au|jusqu a|حتى|الى|-)"
# numeric dates are read on the raw text: normalize() turns "14/12-16/12" into "14 12 16 12"
NUMERIC = re.compile(r"(?<![\d/])(?P<d1>[0-3]?\d)/(?P<m1>[01]?\d)(?:/\d{2,4})?"
                     r"(?:\s*(?:-|–|au|à|a|to|l|7ata|7atta|hatta|until|jusqu'au|حتى|الى)\s*(?:l\s+)?"
                     r"(?P<d2>[0-3]?\d)/(?P<m2>[01]?\d)(?:/\d{2,4})?)?(?![\d/])")


def _month_word(word: str) -> int:
    return next(m for m, r in MONTH_RE.items() if re.fullmatch(r, word))


def _month_of(m: re.Match) -> int:
    return next(k for k in range(1, 13) if m.group(f"m{k}"))


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _next_day_month(today: date, month: int, day: int) -> date | None:
    for year in (today.year, today.year + 1):
        try:
            d = date(year, month, day)
        except ValueError:
            return None
        if d >= today:
            return d
    return None


def _upcoming_month(today: date, month: int) -> tuple[date, date]:
    year = today.year if month >= today.month else today.year + 1
    return _month_bounds(year, month)


def _season(today: date, first: int, last: int) -> tuple[date, date]:
    year = today.year if today.month <= last else today.year + 1
    return date(year, first, 1), _month_bounds(year, last)[1]


def _winter(today: date) -> tuple[date, date]:
    start_year = today.year if today.month == 12 else (today.year - 1 if today.month <= 2 else today.year)
    end = _month_bounds(start_year + 1, 2)[1]
    return date(start_year, 12, 1), end


def _weekend(today: date, nxt: bool) -> tuple[date, date]:
    wd = today.weekday()
    sat = today - timedelta(days=1) if wd == 6 else today + timedelta(days=(5 - wd) % 7)
    if nxt:
        sat += timedelta(days=7)
    return sat, sat + timedelta(days=1)


def extract_dates(text: str, today: date | None = None) -> list[dict]:
    today = today or date.today()
    t = normalize(text)
    taken = [False] * len(t)
    out = []

    def add(m: re.Match, **info):
        s, e = m.span()
        if any(taken[s:e]):
            return
        taken[s:e] = [True] * (e - s)
        for k in ("start", "end"):
            if isinstance(info.get(k), date):
                info[k] = info[k].isoformat()
        out.append({"pos": s, "surface": m.group(0), **info})

    def scan(pattern: str, handler):
        for m in re.finditer(pattern, t):
            res = handler(m)
            if res:
                add(m, **res)

    # 0. numeric dates on the raw text: "14/12", "14/12-16/12", "du 14/12 au 16/12"
    for m in NUMERIC.finditer(text.lower()):
        try:
            m1 = int(m.group("m1"))
            start = 1 <= m1 <= 12 and _next_day_month(today, m1, int(m.group("d1")))
            end = start
            if start and m.group("d2"):
                m2 = int(m.group("m2"))
                end = 1 <= m2 <= 12 and _next_day_month(start, m2, int(m.group("d2")))
        except ValueError:
            continue
        if start and end:
            out.append({"pos": -1, "surface": m.group(0), "type": "range" if end != start else "date",
                        "start": start.isoformat(), "end": end.isoformat()})

    # 0b. ranges over two month words: "14 decembre 7ata l 19 decembre", "du 28 juin au 3 juillet"
    def two_month_range(m):
        start = _next_day_month(today, _month_word(m.group("ma")), int(m.group("d1")))
        end = start and _next_day_month(start, _month_word(m.group("mb")), int(m.group("d2")))
        return start and end and {"type": "range", "start": start, "end": end}
    scan(rf"(?:(?:du|de|from|men|min|mel|من) )?(?P<d1>[0-3]?\d) (?P<ma>{ANY_MONTH_PLAIN}) ?{UNTIL}(?: l)? ?"
         rf"(?P<d2>[0-3]?\d) (?P<mb>{ANY_MONTH_PLAIN})", two_month_range)

    # 1. ranges with a month: "du 10 au 15 juillet", "men 10 l 15 juillet", "from 10 to 15 july", "10-15 juillet"
    def day_range(m):
        month, d1, d2 = _month_of(m), int(m.group("d1")), int(m.group("d2"))
        start = _next_day_month(today, month, d1)
        end = start and _next_day_month(start, month, d2)
        return start and end and {"type": "range", "start": start, "end": end}
    scan(rf"(?:(?:du|de|from|men|min|mel|من) )?(?P<d1>[0-3]?\d) ?{UNTIL}(?: l)? ?(?P<d2>[0-3]?\d) {ANY_MONTH}",
         day_range)

    # 2. day + month: "15 janvier", "le 1er mai", "nhar 15 janvier", "may 1st", "july 10"
    def day_month(m):
        d = _next_day_month(today, _month_of(m), int(m.group("d")))
        return d and {"type": "date", "start": d, "end": d}
    scan(rf"{DAY} {ANY_MONTH}", day_month)
    scan(rf"{ANY_MONTH} {DAY}(?!\d)", day_month)

    # 3. relative days
    scan(_alt(AFTER_TOMORROW), lambda m: {"type": "date", "start": today + timedelta(2), "end": today + timedelta(2)})
    scan(_alt(TOMORROW), lambda m: {"type": "date", "start": today + timedelta(1), "end": today + timedelta(1)})
    scan(_alt(TODAY), lambda m: {"type": "date", "start": today, "end": today})

    # 4. weekend / next week / next month / this week
    scan(rf"(?:{_alt(WEEKEND)}) ?{NEXT}|{NEXT} ?(?:{_alt(WEEKEND)})",
         lambda m: dict(zip(("start", "end"), _weekend(today, True)), type="range"))
    scan(_alt(WEEKEND), lambda m: dict(zip(("start", "end"), _weekend(today, False)), type="range"))

    def next_week(m):
        mon = today + timedelta(days=7 - today.weekday())
        return {"type": "range", "start": mon, "end": mon + timedelta(6)}
    scan(rf"(?:semaine|week|jem3a|jm3a|jom3a|jem3aa|الاسبوع|اسبوع|الجمعه) ?(?:el |l)?{NEXT}|{NEXT} ?(?:semaine|week)", next_week)
    scan(rf"(?:{THIS}) ?(?:semaine|week)|(?:el |l)?(?:jem3a|semaine) {THIS}",
         lambda m: {"type": "range", "start": today, "end": today + timedelta(6 - today.weekday())})

    def next_month(m):
        y, mo = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        return dict(zip(("start", "end"), _month_bounds(y, mo)), type="range")
    scan(rf"(?:mois|month|chhar|شهر|الشهر) ?(?:el |l)?{NEXT}|{NEXT} ?(?:mois|month)", next_month)

    # 5. new year, ramadan
    scan(_alt(NEW_YEAR), lambda m: {"type": "date", "start": date(today.year, 12, 31), "end": date(today.year, 12, 31)})
    scan(_alt(RAMADAN), lambda m: {"type": "event", "name": "ramadan", "note": "lunar calendar: dates vary each year"})

    # 6. weekdays (next occurrence; "nhar jem3a" only, see module docstring)
    for wd, words in WEEKDAYS.items():
        def weekday(m, wd=wd):
            delta = (wd - today.weekday()) % 7 or 7
            d = today + timedelta(days=delta)
            return {"type": "date", "start": d, "end": d}
        scan(rf"(?:(?:nhar|yom|le|on) )?{_alt(words)}(?: {NEXT})?", weekday)

    # 7. durations: "5 jours", "5jours", "3 lyeli", "nharin", "jem3a" alone
    def duration(m):
        n = int(m.group("n"))
        unit = m.group("u")
        if re.fullmatch(_alt(DURATION_UNITS["night"]), unit):
            return {"type": "duration", "nights": n}
        days = n * (7 if re.fullmatch(_alt(DURATION_UNITS[7]), unit) else 1)
        return {"type": "duration", "days": days}
    units = _core(DURATION_UNITS[1] + DURATION_UNITS[7] + DURATION_UNITS["night"])
    scan(rf"(?<![\d/])(?P<n>\d{{1,2}}) ?(?P<u>{units})(?!\w)", duration)

    for word, n in DURATION_WORDS.items():
        key = "nights" if word in ("lilten", "liltin", "ليلتين") else "days"
        scan(_alt([word]), lambda m, n=n, key=key: {"type": "duration", key: n})

    # 8. months alone (without short forms that are also ordinary words: "may", "jan"...), seasons
    for month, words in MONTHS.items():
        rx = _alt([w for w in words if w not in MONTH_ALONE_SKIP])
        scan(rx, lambda m, month=month: dict(zip(("start", "end"), _upcoming_month(today, month)), type="range"))
    for name, ((first, last), words) in SEASONS.items():
        scan(_alt(words), lambda m, f=first, l=last, n=name: dict(zip(("start", "end"), _season(today, f, l)),
                                                                     type="range", season=n))
    scan(_alt(WINTER_WORDS) + "|" + WINTER_DIALECT,
         lambda m: dict(zip(("start", "end"), _winter(today)), type="range", season="winter"))

    return [{k: v for k, v in r.items() if k != "pos"} for r in sorted(out, key=lambda r: r["pos"])]


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "nheb karhba f Djerba men 10 l 15 juillet w ba3d ghodwa nchouf"
    print(text, f"(today = {date.today()})")
    for r in extract_dates(text):
        print(" ", r)
