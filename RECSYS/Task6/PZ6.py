import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "assumptions.txt"
STATEMENTS = [
    "X живёт в Y",
    "X член партии Z",
    "X исполнилось T лет",
    "X индивидуальный предприниматель",
    "X проголосует за кандидата B",
]
TOKEN = re.compile(r"\s*(?:(\d+)\s*\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)|([()])|(and|or|not)\b)", re.IGNORECASE)


def fmt(x):
    return f"{x:.4f}"


def tokenize(text):
    tokens, pos = [], 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"непонятный текст с позиции {pos + 1}: {text[pos:]}")
        number, md, mnd, bracket, word = m.groups()
        if number:
            tokens.append(("fact", int(number), md, mnd))
        else:
            tokens.append((bracket or word.lower(),))
        pos = m.end()
    return tokens


def measure(value):
    try:
        x = float(value)
    except ValueError:
        raise ValueError(f"MD и MND должны быть числами, получено «{value}»") from None
    if not 0 <= x <= 1:
        raise ValueError(f"MD и MND должны быть от 0 до 1, получено {value}")
    return x


def join(name, func, a, b):
    return func(a[0], b[0]), func(a[1], b[1]), f"{name}({a[2]}, {b[2]})", f"{name}({a[3]}, {b[3]})"


class Parser:
    def __init__(self, text):
        self.tokens = tokenize(text.strip())
        self.pos = 0

    def take(self, kind):
        if self.pos < len(self.tokens) and self.tokens[self.pos][0] == kind:
            self.pos += 1
            return self.tokens[self.pos - 1]
        return None

    def parse(self):
        node = self.parse_or()
        if self.pos != len(self.tokens):
            raise ValueError("лишний текст после выражения")
        return node

    def parse_or(self):
        node = self.parse_and()
        while self.take("or"):
            node = join("MAX", max, node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_unary()
        while self.take("and"):
            node = join("MIN", min, node, self.parse_unary())
        return node

    def parse_unary(self):
        if self.take("not"):
            md, mnd, md_txt, mnd_txt = self.parse_unary()
            return 1 - md, 1 - mnd, f"(1 - {md_txt})", f"(1 - {mnd_txt})"
        if self.take("("):
            node = self.parse_or()
            if not self.take(")"):
                raise ValueError("не хватает закрывающей скобки")
            return node
        fact = self.take("fact")
        if not fact:
            raise ValueError("ожидалось утверждение вида N(MD, MND) или скобка")
        _, number, md, mnd = fact
        if not 1 <= number < len(STATEMENTS):
            raise ValueError(f"номер утверждения должен быть от 1 до {len(STATEMENTS) - 1}, {len(STATEMENTS)} это гипотеза")
        md, mnd = measure(md), measure(mnd)
        return md, mnd, fmt(md), fmt(mnd)


def show(txt, value):
    return fmt(value) if txt == fmt(value) else f"{txt} = {fmt(value)}"


def read_assumptions():
    if DATA_FILE.exists():
        lines = DATA_FILE.read_text(encoding="utf-8-sig").splitlines()
        print(f"Предположения загружены из {DATA_FILE.relative_to(BASE_DIR).as_posix()}")
    else:
        print(f"Файл {DATA_FILE.relative_to(BASE_DIR).as_posix()} не найден.")
        print(f"Введите предположения вида N(MD, MND) с AND, OR, NOT (утверждения 1-{len(STATEMENTS) - 1}).")
        lines = [input("E1: "), input("E2 (Enter, чтобы пропустить): ")]
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def conclusion(ku):
    if ku > 1e-12:
        return "гипотеза H скорее подтверждается"
    if ku < -1e-12:
        return "гипотеза H скорее опровергается"
    return "гипотеза H не подтверждается и не опровергается"


def main():
    lines = read_assumptions()
    if not lines:
        raise SystemExit("Нужно хотя бы одно предположение")

    print("\nБаза знаний:")
    for i, statement in enumerate(STATEMENTS, 1):
        print(f"{i}. {statement}" + (" (H)" if i == len(STATEMENTS) else ""))

    results = []
    for i, line in enumerate(lines, 1):
        try:
            md, mnd, md_txt, mnd_txt = Parser(line).parse()
        except ValueError as e:
            raise SystemExit(f"Ошибка в E{i}: {e}")
        label = f"H:E{i}"
        print(f"\nE{i}: ЕСЛИ {line}")
        print(f"ТО {STATEMENTS[-1]}")
        print(f"MD[{label}] = {show(md_txt, md)}")
        print(f"MND[{label}] = {show(mnd_txt, mnd)}")
        print(f"KU[{label}] = {fmt(md)} - {fmt(mnd)} = {fmt(md - mnd)}")
        results.append((md, mnd))

    md, mnd = results[0]
    if len(results) > 1:
        print("\nОбъединение предположений по формуле Шортлиффа:")
        for i, (md2, mnd2) in enumerate(results[1:], 2):
            label = "H:" + ",".join(f"E{k}" for k in range(1, i + 1))
            new_md, new_mnd = md + md2 * (1 - md), mnd + mnd2 * (1 - mnd)
            print(f"MD[{label}] = {fmt(md)} + {fmt(md2)} * (1 - {fmt(md)}) = {fmt(new_md)}")
            print(f"MND[{label}] = {fmt(mnd)} + {fmt(mnd2)} * (1 - {fmt(mnd)}) = {fmt(new_mnd)}")
            md, mnd = new_md, new_mnd

    ku = md - mnd
    label = "H:" + ",".join(f"E{k}" for k in range(1, len(results) + 1))
    print(f"\nИтоговый KU[{label}] = {fmt(md)} - {fmt(mnd)} = {fmt(ku)}")
    print(f"Вывод: {conclusion(ku)}")


if __name__ == "__main__":
    main()