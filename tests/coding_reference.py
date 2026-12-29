# Reference solutions used to verify the coding probes. Keep for your own checks.

# --- count_divisible_above ---
def count_divisible_above(nums, k, m):
    return sum(1 for n in nums if n % k == 0 and n > m)


# --- total_covered_length ---
def total_covered_length(intervals):
    total = 0
    cur_start = cur_end = None
    for s, e in sorted(intervals):
        if cur_end is None or s > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


# --- second_largest_distinct ---
def second_largest_distinct(nums):
    vals = sorted(set(nums))
    return vals[-2] if len(vals) >= 2 else None


# --- run_length_decode ---
def run_length_decode(s):
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        i += 1
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        out.append(ch * (int(s[i:j]) if j > i else 1))
        i = j
    return "".join(out)


# --- is_balanced ---
def is_balanced(s):
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    stack = []
    for ch in s:
        if ch in "([{<":
            stack.append(ch)
        elif ch in pairs:  # noqa: SIM102
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


# --- rotate_clockwise ---
def rotate_clockwise(matrix):
    return [list(row) for row in zip(*matrix[::-1])]


# --- business_days_between ---
import datetime


def business_days_between(d1, d2):
    a = datetime.date.fromisoformat(d1)
    b = datetime.date.fromisoformat(d2)
    n, cur = 0, a
    while cur < b:
        if cur.weekday() < 5:
            n += 1
        cur += datetime.timedelta(days=1)
    return n


# --- average_of_positives ---
def average_of_positives(nums):
    pos = [n for n in nums if n > 0]
    return sum(pos) / len(pos) if pos else 0.0


# --- last_k ---
def last_k(items, k):
    return items[max(len(items) - k, 0) :] if k > 0 else []


# --- parse_duration ---
import re


def parse_duration(s):
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", s)
    h, mi, se = (int(x) if x else 0 for x in m.groups())
    return h * 3600 + mi * 60 + se


# --- longest_run ---
def longest_run(s):
    best = cur = 0
    prev = None
    for ch in s:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        best = max(best, cur)
    return best


# --- top_k_words ---
import re  # noqa: F811
from collections import Counter


def top_k_words(text, k):
    words = re.findall(r"[a-z]+", text.lower())
    ranked = sorted(Counter(words).items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:k]]


# --- min_rooms ---
def min_rooms(meetings):
    events = sorted([(s, 1) for s, _ in meetings] + [(e, -1) for _, e in meetings])
    best = now = 0
    for _, change in events:  # at the same time, an end (-1) sorts before a start
        now += change
        best = max(best, now)
    return best


# --- calculate ---
def calculate(s):
    s = s.replace(" ", "")
    pos = 0

    def factor():
        nonlocal pos
        if s[pos] == "-":
            pos += 1
            return -factor()
        if s[pos] == "(":
            pos += 1
            value = expression()
            pos += 1
            return value
        start = pos
        while pos < len(s) and s[pos].isdigit():
            pos += 1
        return int(s[start:pos])

    def term():
        nonlocal pos
        value = factor()
        while pos < len(s) and s[pos] in "*/":
            op = s[pos]
            pos += 1
            right = factor()
            if op == "*":
                value *= right
            else:
                sign = -1 if (value < 0) != (right < 0) else 1
                value = sign * (abs(value) // abs(right))
        return value

    def expression():
        nonlocal pos
        value = term()
        while pos < len(s) and s[pos] in "+-":
            op = s[pos]
            pos += 1
            value = value + term() if op == "+" else value - term()
        return value

    return expression()


# --- parse_csv_line ---
def parse_csv_line(line):
    fields, i = [], 0
    while True:
        field = ""
        if line[i : i + 1] == '"':
            i += 1
            while line[i] != '"' or line[i + 1 : i + 2] == '"':
                i += 2 if line[i] == '"' else 1
                field += line[i - 1]
            i += 1
        else:
            while i < len(line) and line[i] != ",":
                field += line[i]
                i += 1
        fields.append(field)
        if i >= len(line):
            return fields
        i += 1


# --- run_lru_cache ---
def run_lru_cache(capacity, operations):
    cache, out = {}, []  # a dict keeps insertion order: the oldest key comes first
    for op in operations:
        key = op[1]
        if op[0] == "get":
            if key in cache:
                cache[key] = cache.pop(key)
            out.append(cache.get(key))
            continue
        if key in cache:
            del cache[key]
        elif len(cache) == capacity:
            del cache[next(iter(cache))]
        cache[key] = op[2]
    return out


# --- life_step ---
def life_step(grid):
    h, w = len(grid), len(grid[0])
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    new = []
    for r in range(h):
        row = []
        for c in range(w):
            n = sum(grid[(r + a) % h][(c + b) % w] for a, b in steps)
            row.append(int(n == 3 or (n == 2 and grid[r][c] == 1)))
        new.append(row)
    return new


# --- add_business_days ---
def add_business_days(day, n, holidays):
    from datetime import date, timedelta

    current, left = date.fromisoformat(day), abs(n)
    while left:
        current += timedelta(days=1 if n > 0 else -1)
        if current.weekday() < 5 and current.isoformat() not in holidays:
            left -= 1
    return current.isoformat()


# --- merge_intervals ---
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


# --- first_index ---
def first_index(nums, target):
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(nums) and nums[lo] == target else -1


# --- roman_to_int ---
def roman_to_int(s):
    pairs = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
        (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]  # fmt: skip
    for number in range(1, 4000):
        left, text = number, ""
        for value, symbol in pairs:
            text += symbol * (left // value)
            left %= value
        if text == s:
            return number
    return None


# --- wrap_text ---
def wrap_text(text, width):
    lines, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) <= width:
            current += " " + word
            continue
        if current:
            lines.append(current)
        while len(word) > width:
            lines.append(word[:width])
            word = word[width:]
        current = word
    return [*lines, current] if current else lines


# --- task_order ---
def task_order(deps):
    needs = {name: set(before) for name, before in deps.items()}
    for before in deps.values():
        for name in before:
            needs.setdefault(name, set())
    done = []
    while len(done) < len(needs):
        ready = [t for t in needs if t not in done and needs[t] <= set(done)]
        if not ready:
            return None
        done.append(min(ready))
    return done


# --- longest_k_distinct ---
def longest_k_distinct(s, k):
    counts, start, best = {}, 0, (0, 0)
    for end, ch in enumerate(s, 1):
        counts[ch] = counts.get(ch, 0) + 1
        while len(counts) > k:
            counts[s[start]] -= 1
            if not counts[s[start]]:
                del counts[s[start]]
            start += 1
        if end - start > best[1] - best[0]:
            best = (start, end)
    return s[best[0] : best[1]]


# --- compare_versions ---
def compare_versions(a, b):
    def key(version):
        core, _, tag = version.partition("-")
        parts = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in tag.split(".")]
        return [int(n) for n in core.split(".")], not tag, parts if tag else []

    return (key(a) > key(b)) - (key(a) < key(b))


# --- flatten_dict ---
def flatten_dict(d):
    flat = {}
    for name, value in d.items():
        if isinstance(value, dict) and value:
            for path, inner in flatten_dict(value).items():
                flat[f"{name}.{path}"] = inner
        else:
            flat[name] = value
    return flat


# --- count_subarrays ---
def count_subarrays(nums, k):
    seen, total, count = {0: 1}, 0, 0
    for n in nums:
        total += n
        count += seen.get(total - k, 0)
        seen[total] = seen.get(total, 0) + 1
    return count


# --- format_ranges ---
def format_ranges(nums):
    runs = []
    for n in sorted(set(nums)):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    parts = []
    for run in runs:
        parts += [f"{run[0]}-{run[-1]}"] if len(run) >= 3 else map(str, run)
    return ",".join(parts)


# --- decode_nested ---
def decode_nested(s):
    stack, text, count = [], "", 0
    for ch in s:
        if ch.isdigit():
            count = count * 10 + int(ch)
        elif ch == "[":
            stack.append((text, count))
            text, count = "", 0
        elif ch == "]":
            before, times = stack.pop()
            text = before + text * times
        else:
            text += ch
    return text


# --- fewest_coins ---
def fewest_coins(coins, amount):
    best = [0] + [None] * amount
    for total in range(1, amount + 1):
        options = [
            best[total - c] for c in coins if c <= total and best[total - c] is not None
        ]
        best[total] = min(options) + 1 if options else None
    return -1 if best[amount] is None else best[amount]


# --- glob_match ---
def glob_match(pattern, s):
    reach = [True] + [False] * len(s)  # reach[i]: the pattern so far matches s[:i]
    for p in pattern:
        if p == "*":
            for i in range(1, len(s) + 1):
                reach[i] = reach[i] or reach[i - 1]
        else:
            reach = [False] + [reach[i] and p in ("?", s[i]) for i in range(len(s))]
    return reach[-1]


# --- monthly_dates ---
def monthly_dates(start, count):
    from calendar import monthrange

    year, month, day = map(int, start.split("-"))
    dates = []
    for i in range(count):
        y, m = year + (month - 1 + i) // 12, (month - 1 + i) % 12 + 1
        dates.append(f"{y:04}-{m:02}-{min(day, monthrange(y, m)[1]):02}")
    return dates
