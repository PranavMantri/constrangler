"""Fresh task bank for the intake coding experiment (24 new tasks).

Same format as tasks.py. TASKS is a list of 24 task templates. Each template is a dict:

    id        short snake_case id
    func      name of the function the user wants
    area      everyday area of the task (for the README only)
    request   the user's opening request; it leaves three details unstated
    switches  three dicts {key, category, default_text, alt_text}
    ref       ref(flags) -> full source code of a correct solution, for
              flags = {switch key: "default" | "alt"}
    inputs    list of argument tuples (JSON values only)

Categories:
    B1  number format, rounding, precision, units of the result
    B2  what to do with empty, missing or invalid input
    B3  ordering and tie rules
    B4  which items to include or exclude, boundaries, case sensitivity

The reference source starts with one constant per switch (for example
ROUND_ALT = True) and then the function. Standard library only, no I/O.
Run validate_fresh.py after any change to this file.
"""

import itertools
import textwrap

CATEGORIES = {
    "B1": "number format, rounding, precision, units of the result",
    "B2": "what to do with empty, missing or invalid input",
    "B3": "ordering and tie rules",
    "B4": "which items to include or exclude, boundaries, case sensitivity",
}


def switch_keys(task):
    return [s["key"] for s in task["switches"]]


def default_flags(task):
    return {k: "default" for k in switch_keys(task)}


def all_flag_settings(task):
    """All 8 flag dicts of a task, the all-default one first."""
    keys = switch_keys(task)
    return [
        dict(zip(keys, combo)) for combo in itertools.product(("default", "alt"), repeat=len(keys))
    ]


def _make_ref(keys, body):
    body = textwrap.dedent(body).strip("\n") + "\n"

    def ref(flags):
        lines = []
        for k in keys:
            value = flags[k]
            if value not in ("default", "alt"):
                raise ValueError("flag %r must be 'default' or 'alt'" % k)
            lines.append("%s_ALT = %s" % (k.upper(), value == "alt"))
        return "\n".join(lines) + "\n\n\n" + body

    return ref


def _task(id, func, area, request, switches, body, inputs):
    sw = [{"key": k, "category": c, "default_text": d, "alt_text": a} for (k, c, d, a) in switches]
    return {
        "id": id,
        "func": func,
        "area": area,
        "request": request,
        "switches": sw,
        "ref": _make_ref([s["key"] for s in sw], body),
        "inputs": inputs,
    }


TASKS = []

# ---------------------------------------------------------------- 1
TASKS.append(
    _task(
        "format_duration",
        "format_duration",
        "text formatting of durations",
        "Write a Python function format_duration(seconds) that turns a number of "
        "seconds into a short text with hours and minutes, like '1h 5m' for 3900 "
        "seconds. A duration under one hour has only the minutes part, like '5m'.",
        [
            (
                "secs",
                "B1",
                "Drop any leftover seconds, so 119 seconds is '1m'.",
                "Round to the nearest minute, so 119 seconds is '2m'.",
            ),
            (
                "negative",
                "B2",
                "A negative number of seconds gives '0m'.",
                "A negative number is formatted like the positive one with a minus sign in front, like '-5m'.",
            ),
            (
                "zeromin",
                "B4",
                "When the minutes part is zero, leave it out, so 7200 seconds is '2h'.",
                "Always show the minutes part, so 7200 seconds is '2h 0m'.",
            ),
        ],
        """
    def format_duration(seconds):
        sign = ""
        if seconds < 0:
            if not NEGATIVE_ALT:
                return "0m"
            sign = "-"
            seconds = -seconds
        if SECS_ALT:
            minutes = (seconds + 30) // 60
        else:
            minutes = seconds // 60
        h, m = divmod(minutes, 60)
        if h == 0:
            text = "%dm" % m
        elif m == 0 and not ZEROMIN_ALT:
            text = "%dh" % h
        else:
            text = "%dh %dm" % (h, m)
        return sign + text
    """,
        [
            (3900,),
            (300,),
            (0,),
            (5400,),
            (91800,),
            (119,),
            (3950,),
            (45,),
            (-300,),
            (-3900,),
            (-5400,),
            (7200,),
            (3600,),
            (86400,),
            (-7200,),
            (3590,),
        ],
    )
)

# ---------------------------------------------------------------- 2
TASKS.append(
    _task(
        "grade_counts",
        "grade_counts",
        "school grades",
        "Write a Python function grade_counts(scores) that counts how many test "
        "scores fall in each letter grade: 'A' for 90 and up, 'B' for 80 to 89, "
        "'C' for 70 to 79, 'D' for 60 to 69 and 'F' below 60. It returns a dict "
        "from letter to count. Each score is a number, or None if the student "
        "was absent.",
        [
            (
                "decimals",
                "B1",
                "Grade a score with decimals as it is, so 89.6 is below 90 and gets a 'B'.",
                "Round each score to the nearest whole number before grading, so 89.6 becomes 90 and gets an 'A'.",
            ),
            (
                "absent",
                "B2",
                "Leave the None entries out of the counts.",
                "Count each None as an 'F'.",
            ),
            (
                "unused",
                "B4",
                "Leave out the letters that no score falls in.",
                "Include all five letters in the dict, with 0 for a letter that no score falls in.",
            ),
        ],
        """
    def grade_counts(scores):
        counts = {}
        if UNUSED_ALT:
            counts = {letter: 0 for letter in "ABCDF"}
        for s in scores:
            if s is None:
                if not ABSENT_ALT:
                    continue
                s = 0
            if DECIMALS_ALT:
                s = int(s + 0.5)
            if s >= 90:
                letter = "A"
            elif s >= 80:
                letter = "B"
            elif s >= 70:
                letter = "C"
            elif s >= 60:
                letter = "D"
            else:
                letter = "F"
            counts[letter] = counts.get(letter, 0) + 1
        return counts
    """,
        [
            ([95, 85, 75, 65, 55],),
            ([90, 80, 70, 60, 59, 100],),
            ([91, 92, 83, 74, 65, 40, 30],),
            ([99, 89, 79, 69, 50],),
            ([100, 88, 77, 66, 0],),
            ([95, 85, 75, 65, 55, 89.6],),
            ([92, 81, 84, 79.7, 71, 63, 42],),
            ([90, 80, 70, 60, 50, 59.8],),
            ([95, 85, 75, 65, 55, None],),
            ([None, 91, 82, 73, 64, None, 12],),
            ([90, None, 80, 70, 60, 30],),
            ([95, 85],),
            ([70, 71, 72],),
            ([],),
            ([None, 89.6],),
            ([88.7, None, None],),
        ],
    )
)

# ---------------------------------------------------------------- 3
TASKS.append(
    _task(
        "stock_alerts",
        "stock_alerts",
        "inventory",
        "Write a Python function stock_alerts(stock, threshold) that returns the "
        "names of the items that are running low. stock is a dict from item name "
        "to the quantity on hand (or None if the item has not been counted yet), "
        "and threshold is the reorder level.",
        [
            (
                "uncounted",
                "B2",
                "An item whose quantity is None is not in the result.",
                "An item whose quantity is None is in the result, because someone has to check it.",
            ),
            (
                "order",
                "B3",
                "List the items in the order they have in the dict.",
                "List the items in alphabetical order.",
            ),
            (
                "atlevel",
                "B4",
                "An item is low only when its quantity is below the threshold.",
                "An item is also low when its quantity is exactly at the threshold.",
            ),
        ],
        """
    def stock_alerts(stock, threshold):
        names = []
        for name, qty in stock.items():
            if qty is None:
                if UNCOUNTED_ALT:
                    names.append(name)
            elif qty < threshold or (ATLEVEL_ALT and qty == threshold):
                names.append(name)
        if ORDER_ALT:
            names.sort()
        return names
    """,
        [
            ({"bolts": 3, "nuts": 50}, 10),
            ({"apples": 2, "bread": 1, "milk": 30}, 5),
            ({}, 5),
            ({"pens": 40, "tape": 25}, 10),
            ({"glue": 0}, 1),
            ({"ink": None, "paper": 80}, 20),
            ({"caps": 4, "hats": None, "ties": 90}, 10),
            ({"lamps": None}, 3),
            ({"rice": 1, "beans": 2, "oats": 70}, 5),
            ({"zinc": 0, "iron": 3, "gold": 1}, 4),
            ({"tea": 9, "jam": 2, "egg": 5, "ham": 20}, 10),
            ({"soap": 10, "wipes": 40}, 10),
            ({"cups": 2, "lids": 5, "straws": 8}, 5),
            ({"keys": 7}, 7),
            ({"wax": None, "dye": 6, "oil": 6}, 6),
            ({"yarn": 3, "felt": None}, 8),
        ],
    )
)

# ---------------------------------------------------------------- 4
TASKS.append(
    _task(
        "rank_runners",
        "rank_runners",
        "ranking race results",
        "Write a Python function rank_runners(results) that takes a list of "
        "[name, time] entries from a race, where time is the finish time in "
        "seconds (or None if the runner did not finish), and returns a list of "
        "[name, place] pairs, fastest first. The fastest runner has place 1, and "
        "runners with the same time share a place and stay in their input order.",
        [
            (
                "tenths",
                "B1",
                "Compare the times exactly as given, so 61.2 is faster than 61.4.",
                "Round each time to the nearest whole second before comparing, so 61.2 and 61.4 are the same time.",
            ),
            (
                "dnf",
                "B2",
                "Leave out the runners whose time is None.",
                "List the runners whose time is None at the end, with None as their place.",
            ),
            (
                "places",
                "B3",
                "After a tie the next place is skipped, so two runners tied for first have places 1 and 1 and the next runner has place 3.",
                "After a tie the next place is not skipped, so two runners tied for first have places 1 and 1 and the next runner has place 2.",
            ),
        ],
        """
    def rank_runners(results):
        done = []
        for name, t in results:
            if t is not None:
                done.append((name, int(t + 0.5) if TENTHS_ALT else t))
        done.sort(key=lambda r: r[1])
        out = []
        place = 0
        prev = None
        for i, (name, t) in enumerate(done):
            if t != prev:
                place = place + 1 if PLACES_ALT else i + 1
                prev = t
            out.append([name, place])
        if DNF_ALT:
            out.extend([name, None] for name, t in results if t is None)
        return out
    """,
        [
            ([["Ann", 62], ["Bob", 58], ["Cy", 71]],),
            ([["Dee", 300]],),
            ([],),
            ([["Eli", 45.2], ["Fay", 47.9], ["Gus", 44.1]],),
            ([["Hal", 120], ["Ida", 120]],),
            ([["Lee", 50], ["Jo", 61.2], ["Kim", 61.4]],),
            ([["Max", 61.4], ["Ned", 61.2]],),
            ([["Oz", 99.7], ["Pia", 100.1], ["Quin", 80]],),
            ([["Rae", 55], ["Sam", None], ["Tom", 52]],),
            ([["Uma", None]],),
            ([["Val", 90], ["Wes", 85], ["Xia", None], ["Yul", None]],),
            ([["Abe", 30], ["Bea", 30], ["Cal", 40]],),
            ([["Dan", 12], ["Eve", 15], ["Flo", 15], ["Gil", 20]],),
            ([["Hy", 7], ["Ike", 7], ["Jan", 7], ["Kay", 9]],),
            ([["Lou", 61.2], ["Mia", 61.4], ["Nat", None], ["Oto", 70]],),
            ([["Pam", None], ["Rex", 33], ["Sue", 33], ["Ty", 34]],),
        ],
    )
)

# ---------------------------------------------------------------- 5
TASKS.append(
    _task(
        "merge_slots",
        "merge_slots",
        "intervals",
        "Write a Python function merge_slots(slots) that takes a list of booked "
        "time slots, each a [start, end] pair of whole hours like [9, 12], and "
        "merges the slots that overlap. It returns the merged list of "
        "[start, end] pairs.",
        [
            (
                "backwards",
                "B2",
                "A slot whose end is before its start is a mistake, so leave it out.",
                "A slot whose end is before its start has its two numbers swapped, so put them the right way round and use it.",
            ),
            (
                "order",
                "B3",
                "Return the merged slots sorted by start time.",
                "Return each merged slot at the place where its first slot is in the input list.",
            ),
            (
                "touching",
                "B4",
                "Slots that only touch, like [9, 11] and [11, 13], are also merged into one.",
                "Slots that only touch, like [9, 11] and [11, 13], stay separate.",
            ),
        ],
        """
    def merge_slots(slots):
        items = []
        for pos, (s, e) in enumerate(slots):
            if e < s:
                if not BACKWARDS_ALT:
                    continue
                s, e = e, s
            items.append((s, e, pos))
        items.sort()
        merged = []
        for s, e, pos in items:
            last = merged[-1] if merged else None
            if last and (s < last[1] or (s == last[1] and not TOUCHING_ALT)):
                last[1] = max(last[1], e)
                last[2] = min(last[2], pos)
            else:
                merged.append([s, e, pos])
        if ORDER_ALT:
            merged.sort(key=lambda m: m[2])
        return [[s, e] for s, e, pos in merged]
    """,
        [
            ([[9, 12], [11, 14]],),
            ([[1, 3], [5, 8]],),
            ([],),
            ([[8, 10]],),
            ([[9, 17], [10, 11], [13, 15]],),
            ([[1, 2], [14, 12]],),
            ([[3, 5], [9, 6]],),
            ([[10, 8]],),
            ([[13, 15], [9, 10]],),
            ([[20, 22], [1, 3], [2, 5]],),
            ([[7, 8], [1, 2], [4, 5]],),
            ([[9, 11], [11, 13]],),
            ([[1, 2], [2, 3], [3, 4]],),
            ([[5, 7], [7, 9], [10, 12]],),
            ([[11, 9], [11, 12]],),
            ([[6, 8], [1, 3], [8, 9]],),
        ],
    )
)

# ---------------------------------------------------------------- 6
TASKS.append(
    _task(
        "initials",
        "initials",
        "names",
        "Write a Python function initials(name) that returns the initials of a "
        "person's name in upper case. For example 'mary ann smith' gives 'MAS'.",
        [
            (
                "blank",
                "B2",
                "For an empty name, return an empty string.",
                "For an empty name, return '?'.",
            ),
            (
                "comma",
                "B3",
                "Take the initials in the order the words are written, so 'Smith, John' gives 'SJ'.",
                "A name written as 'Smith, John' is last name first, so give the first name's initial first: 'JS'.",
            ),
            (
                "hyphen",
                "B4",
                "A hyphenated part counts as one word, so 'Jean-Luc Picard' gives 'JP'.",
                "Each half of a hyphenated part gets its own initial, so 'Jean-Luc Picard' gives 'JLP'.",
            ),
        ],
        """
    def initials(name):
        if COMMA_ALT and "," in name:
            last, first = name.split(",", 1)
            name = first + " " + last
        name = name.replace(",", " ")
        if HYPHEN_ALT:
            name = name.replace("-", " ")
        letters = [word[0].upper() for word in name.split()]
        if not letters:
            return "?" if BLANK_ALT else ""
        return "".join(letters)
    """,
        [
            ("mary ann smith",),
            ("Bob",),
            ("ada lovelace",),
            ("John Ronald Reuel Tolkien",),
            ("li wei",),
            ("",),
            ("   ",),
            (" ",),
            ("Smith, John",),
            ("curie, marie",),
            ("Doe, Jane Q",),
            ("Jean-Luc Picard",),
            ("anna-maria lopez",),
            ("Kim Smith-Jones",),
            ("Lloyd-Webber, Andrew",),
            ("Day-Lewis, Daniel",),
        ],
    )
)

# ---------------------------------------------------------------- 7
TASKS.append(
    _task(
        "group_by_city",
        "group_by_city",
        "grouping addresses",
        "Write a Python function group_by_city(people) that takes a list of "
        "[name, city] entries and returns a dict from each city to the list of "
        "the names of the people who live there. The city is None when it is "
        "not known.",
        [
            (
                "unknown",
                "B2",
                "Leave out the people whose city is None.",
                "Put the people whose city is None under the key 'Unknown'.",
            ),
            (
                "names",
                "B3",
                "Within a city, keep the names in the order they have in the input list.",
                "Within a city, sort the names A to Z.",
            ),
            (
                "spelling",
                "B4",
                "City names that differ only in upper or lower case, like 'oslo' and 'Oslo', are different cities.",
                "City names that differ only in upper or lower case are the same city, and the key is the spelling of its first entry.",
            ),
        ],
        """
    def group_by_city(people):
        groups = {}
        keys = {}
        for name, city in people:
            if city is None:
                if not UNKNOWN_ALT:
                    continue
                city = "Unknown"
            if SPELLING_ALT:
                city = keys.setdefault(city.lower(), city)
            groups.setdefault(city, []).append(name)
        if NAMES_ALT:
            for city in groups:
                groups[city].sort()
        return groups
    """,
        [
            ([["Ann", "Oslo"], ["Bob", "Rome"]],),
            ([["Al", "Paris"], ["Bea", "Paris"], ["Cy", "Lima"]],),
            ([],),
            ([["Dee", "Kyiv"]],),
            ([["Ed", "Bonn"], ["Flo", "Cork"], ["Gus", "Bonn"], ["Hal", "Cork"]],),
            ([["Ivy", None], ["Jo", "Riga"]],),
            ([["Kim", None]],),
            ([["Lea", "Nice"], ["Max", None], ["Ned", None]],),
            ([["Zoe", "Oslo"], ["Amy", "Oslo"]],),
            ([["Tom", "Bern"], ["Sam", "Bern"], ["Ray", "Pisa"]],),
            ([["Uma", "Lyon"], ["Val", "Graz"], ["Abe", "Lyon"], ["Bo", "Graz"]],),
            ([["Pia", "oslo"], ["Quin", "Oslo"]],),
            ([["Rob", "ROME"], ["Sue", "Rome"], ["Tia", "Bath"]],),
            ([["Vic", "Lima"], ["Wes", "lima"], ["Xan", "LIMA"]],),
            ([["Yan", "york"], ["Abe", "York"], ["Cal", None]],),
            ([["Dot", None], ["Bix", None]],),
        ],
    )
)

# ---------------------------------------------------------------- 8
TASKS.append(
    _task(
        "latest_version",
        "latest_version",
        "parsing version strings",
        "Write a Python function latest_version(versions) that takes a list of "
        "version strings like '1.4.2' or '2.0' and returns the one with the "
        "highest version number.",
        [
            (
                "none",
                "B2",
                "For an empty list, return None.",
                "For an empty list, return an empty string.",
            ),
            (
                "equal",
                "B3",
                "If two strings stand for the same version, like '2.0' and '2.0.0', return the one that comes first in the list.",
                "If two strings stand for the same version, like '2.0' and '2.0.0', return the one that comes last in the list.",
            ),
            (
                "beta",
                "B4",
                "A pre-release like '3.0.0-beta' counts like any other version, as version 3.0.0.",
                "Leave out pre-release versions, the ones with a '-' suffix like '3.0.0-beta'.",
            ),
        ],
        """
    def latest_version(versions):
        best = None
        best_key = None
        for v in versions:
            if BETA_ALT and "-" in v:
                continue
            nums = [int(p) for p in v.split("-")[0].split(".")]
            while nums and nums[-1] == 0:
                nums.pop()
            if best is None or nums > best_key or (EQUAL_ALT and nums == best_key):
                best, best_key = v, nums
        if best is None:
            return "" if NONE_ALT else None
        return best
    """,
        [
            (["1.4.2", "1.10.0", "1.9.9"],),
            (["2.0"],),
            (["0.9", "1.0", "0.10"],),
            (["3.2.1", "3.2", "3.1.9"],),
            (["10.0.1", "9.9.9", "10.0"],),
            ([],),
            (["2.0", "2.0.0"],),
            (["1.5", "1.2", "1.5.0"],),
            (["4.0.0", "4", "3.9"],),
            (["1.0", "0.9", "1.0.0", "1"],),
            (["2.9", "3.0.0-beta"],),
            (["1.0.0-rc1", "0.9.5", "0.9"],),
            (["5.1", "5.2-beta", "5.0"],),
            (["2.0.0-beta"],),
            (["2.0-beta", "2.0"],),
            (["1.1-alpha", "1.1.0-beta"],),
        ],
    )
)

# ---------------------------------------------------------------- 9
TASKS.append(
    _task(
        "runner_up",
        "runner_up",
        "second place in a competition",
        "Write a Python function runner_up(scores) that takes a dict from player "
        "name to score and returns the name of the player in second place.",
        [
            (
                "alone",
                "B2",
                "If there is no second place, return None.",
                "If there is no second place, return the name of the winner.",
            ),
            (
                "ties",
                "B3",
                "Players with the same score are ranked in the order they have in the dict.",
                "Players with the same score are ranked by name, A to Z.",
            ),
            (
                "shared",
                "B4",
                "If two players share the top score, the second of them is the runner-up.",
                "If two or more players share the top score, they are all winners, and the runner-up is the best player with a lower score.",
            ),
        ],
        """
    def runner_up(scores):
        names = list(scores)
        if TIES_ALT:
            names.sort()
        names.sort(key=lambda n: -scores[n])
        if not names:
            return None
        if SHARED_ALT:
            rest = [n for n in names if scores[n] < scores[names[0]]]
        else:
            rest = names[1:]
        if rest:
            return rest[0]
        return names[0] if ALONE_ALT else None
    """,
        [
            ({"Ann": 9, "Bob": 7, "Cy": 5},),
            ({"Dee": 3, "Ed": 8},),
            ({},),
            ({"Flo": 10, "Gus": 20, "Hal": 15, "Ivy": 5},),
            ({"Jo": 1, "Kim": 2, "Lee": 3},),
            ({"Max": 4},),
            ({"Ned": 0},),
            ({"Oz": 77},),
            ({"Zed": 9, "Bob": 7, "Amy": 7},),
            ({"Pat": 5, "Tom": 3, "Sam": 3, "Ray": 1},),
            ({"Uma": 8, "Val": 6, "Abe": 6},),
            ({"Abe": 9, "Bea": 9, "Cal": 7},),
            ({"Dan": 5, "Eve": 5, "Fay": 5, "Gil": 2},),
            ({"Hy": 3, "Ike": 8, "Jan": 8},),
            ({"Wes": 6, "Kai": 6},),
            ({"Yan": 4, "Xia": 4, "Lou": 1},),
        ],
    )
)

# ---------------------------------------------------------------- 10
TASKS.append(
    _task(
        "to_fahrenheit",
        "to_fahrenheit",
        "unit conversion",
        "Write a Python function to_fahrenheit(temps) that converts a list of "
        "temperature readings from Celsius to Fahrenheit. A reading is None when "
        "the sensor gave no value.",
        [
            (
                "round",
                "B1",
                "Give each result as a plain number, with no rounding.",
                "Round each result to a whole number of degrees.",
            ),
            (
                "gap",
                "B2",
                "A None reading stays None in the result, so the list keeps its length.",
                "Leave the None readings out of the result.",
            ),
            (
                "impossible",
                "B4",
                "Convert every reading, whatever its value is.",
                "Leave out readings below -273.15, because nothing can be that cold.",
            ),
        ],
        """
    def to_fahrenheit(temps):
        out = []
        for t in temps:
            if t is None:
                if not GAP_ALT:
                    out.append(None)
                continue
            if IMPOSSIBLE_ALT and t < -273.15:
                continue
            f = t * 9 / 5 + 32
            out.append(round(f) if ROUND_ALT else f)
        return out
    """,
        [
            ([0, 100],),
            ([20, 25, 30],),
            ([-40],),
            ([],),
            ([5, 10, 15, 35],),
            ([21, 22],),
            ([36.6],),
            ([18, 20, 23.4],),
            ([None, 20],),
            ([10, None, None, 30],),
            ([None],),
            ([-300, 0],),
            ([25, -500, 30],),
            ([-275],),
            ([None, 21.5, -280],),
            ([-400, None, 37],),
        ],
    )
)

# ---------------------------------------------------------------- 11
TASKS.append(
    _task(
        "attendance_rate",
        "attendance_rate",
        "school attendance",
        "Write a Python function attendance_rate(marks) that returns the percent "
        "of school days a student attended, from 0 to 100. Each mark in the list "
        "is 'P' (present), 'A' (absent) or 'L' (arrived late).",
        [
            (
                "round",
                "B1",
                "Return the percent as a plain float, with no rounding.",
                "Round the percent to a whole number.",
            ),
            (
                "nodays",
                "B2",
                "For an empty list, return 0.",
                "For an empty list, return 100, because the student missed nothing.",
            ),
            (
                "late",
                "B4",
                "A late day counts as attended.",
                "A late day does not count as attended.",
            ),
        ],
        """
    def attendance_rate(marks):
        if not marks:
            return 100 if NODAYS_ALT else 0
        attended = sum(1 for m in marks if m == "P" or (m == "L" and not LATE_ALT))
        rate = 100 * attended / len(marks)
        return round(rate) if ROUND_ALT else rate
    """,
        [
            (["P", "P", "A", "P"],),
            (["P"] * 5,),
            (["A", "A"],),
            (["P", "A"],),
            (["P", "P", "P", "A", "A"],),
            (["A"] + ["P"] * 9,),
            (["P"] * 11 + ["A"] * 5,),
            (["P"] * 13 + ["A"] * 3,),
            (["A"] + ["P"] * 15,),
            ([],),
            (["P", "L", "A", "P"],),
            (["L"],),
            (["P", "P", "L", "A", "L"],),
            (["L"] + ["P"] * 8 + ["A"],),
            (["P"] * 9 + ["L"] * 2 + ["A"] * 5,),
            (["L"] * 3 + ["P"] * 4 + ["A"] * 9,),
        ],
    )
)

# ---------------------------------------------------------------- 12
TASKS.append(
    _task(
        "average_speed",
        "average_speed",
        "measurements of a trip",
        "Write a Python function average_speed(legs) that returns the average "
        "speed in km/h over a whole trip. Each leg of the trip is a "
        "[km, minutes] pair, and km is None when the GPS lost the signal on "
        "that leg.",
        [
            (
                "round",
                "B1",
                "Return the speed as a plain float, with no rounding.",
                "Round the speed to one decimal place.",
            ),
            (
                "nosignal",
                "B2",
                "Leave out a leg whose km is None, both its distance and its minutes.",
                "Count the minutes of a leg whose km is None, with 0 km for its distance.",
            ),
            (
                "stops",
                "B4",
                "A leg with 0 km is a rest stop, and its minutes count as part of the trip.",
                "Leave out the legs with 0 km, so the result is the speed while moving.",
            ),
        ],
        """
    def average_speed(legs):
        km_total = 0
        min_total = 0
        for km, minutes in legs:
            if km is None:
                if NOSIGNAL_ALT:
                    min_total += minutes
                continue
            if STOPS_ALT and km == 0:
                continue
            km_total += km
            min_total += minutes
        if min_total == 0:
            return 0
        speed = 60 * km_total / min_total
        return round(speed, 1) if ROUND_ALT else speed
    """,
        [
            ([[30, 30]],),
            ([[10, 60], [20, 60]],),
            ([[5, 30], [5, 20], [2, 10]],),
            ([[90, 60], [45, 30]],),
            ([[12, 40], [18, 50]],),
            ([[28, 125]],),
            ([[51, 250]],),
            ([[4, 60], [3, 65]],),
            ([[20, 30], [None, 30]],),
            ([[None, 15], [15, 45]],),
            ([[10, 20], [None, 20], [10, 20]],),
            ([[30, 40], [0, 20]],),
            ([[10, 30], [0, 60], [10, 30]],),
            ([[0, 10], [25, 50]],),
            ([[None, 25], [28, 100], [0, 25]],),
            ([[51, 200], [0, 50]],),
        ],
    )
)

# ---------------------------------------------------------------- 13
TASKS.append(
    _task(
        "time_slots",
        "time_slots",
        "appointment schedules",
        "Write a Python function time_slots(start, end, step) that returns the "
        "list of appointment start times between start and end, one every step "
        "minutes. Times are 24-hour strings such as '14:30'.",
        [
            (
                "pad",
                "B1",
                "Write hours below 10 with a leading zero, like '09:00'.",
                "Write hours below 10 without a leading zero, like '9:00'.",
            ),
            (
                "overnight",
                "B2",
                "If end is earlier than start, return an empty list.",
                "If end is earlier than start, the range runs past midnight into the next day.",
            ),
            (
                "partial",
                "B4",
                "Only list an appointment if all of its step minutes fit before end.",
                "Also list a last appointment that starts before end but has less than step minutes left.",
            ),
        ],
        """
    def time_slots(start, end, step):
        s = int(start.split(":")[0]) * 60 + int(start.split(":")[1])
        e = int(end.split(":")[0]) * 60 + int(end.split(":")[1])
        if e < s:
            if not OVERNIGHT_ALT:
                return []
            e += 24 * 60
        out = []
        t = s
        while t + step <= e or (PARTIAL_ALT and t < e):
            h, m = divmod(t % (24 * 60), 60)
            out.append(("%d:%02d" if PAD_ALT else "%02d:%02d") % (h, m))
            t += step
        return out
    """,
        [
            ("10:00", "12:00", 30),
            ("14:00", "15:00", 20),
            ("13:30", "13:30", 15),
            ("22:00", "23:00", 60),
            ("10:15", "11:45", 45),
            ("09:00", "10:00", 30),
            ("08:30", "09:30", 20),
            ("07:00", "11:00", 60),
            ("22:00", "00:00", 60),
            ("23:00", "00:00", 20),
            ("21:30", "00:00", 30),
            ("10:00", "11:00", 40),
            ("14:00", "15:15", 30),
            ("16:00", "16:30", 45),
            ("09:00", "10:00", 45),
            ("23:00", "01:00", 50),
        ],
    )
)

# ---------------------------------------------------------------- 14
TASKS.append(
    _task(
        "nearest_stop",
        "nearest_stop",
        "distances along a road",
        "Write a Python function nearest_stop(stops, position) that finds the bus "
        "stop closest to a position along a road. stops is a list of [name, km] "
        "pairs, position is in km, and the result is [name, distance] for the "
        "closest stop.",
        [
            (
                "round",
                "B1",
                "Give the distance as a plain number, with no rounding.",
                "Round the distance to a whole number of km.",
            ),
            (
                "nostops",
                "B2",
                "For an empty list of stops, return None.",
                "For an empty list of stops, return an empty list.",
            ),
            (
                "ties",
                "B3",
                "If two stops are equally close, return the one that comes first in the list.",
                "If two stops are equally close, return the one further along the road, with the higher km.",
            ),
        ],
        """
    def nearest_stop(stops, position):
        if not stops:
            return [] if NOSTOPS_ALT else None
        best = None
        for name, km in stops:
            d = abs(km - position)
            if best is None or d < best[1] or (TIES_ALT and d == best[1] and km > best[2]):
                best = (name, d, km)
        name, d, km = best
        return [name, round(d) if ROUND_ALT else d]
    """,
        [
            ([["A", 2], ["B", 9]], 3),
            ([["Mill", 10]], 10),
            ([["Park", 5], ["Quay", 20], ["Zoo", 11]], 12),
            ([["North", 0], ["South", 40]], 35),
            ([["X", 7], ["Y", 3]], 4),
            ([["Inn", 6], ["Jet", 2], ["Kiln", 9]], 8),
            ([["Dock", 12.4]], 10),
            ([["Elm", 1], ["Fir", 8.7]], 7),
            ([["Gate", 3.2], ["Hill", 30]], 0),
            ([], 5),
            ([], 0),
            ([], 12.5),
            ([["Low", 4], ["High", 8]], 6),
            ([["West", 5], ["East", 15]], 10),
            ([["P", 1], ["Q", 3], ["R", 9]], 2),
            ([["S", 4], ["T", 7]], 5.5),
        ],
    )
)

# ---------------------------------------------------------------- 15
TASKS.append(
    _task(
        "best_deal",
        "best_deal",
        "comparing shop offers",
        "Write a Python function best_deal(offers) that picks the cheapest offer "
        "for a product. Each offer is a [shop, price, shipping] entry, where "
        "shipping is None if the shop does not say what it charges, and the "
        "result is [shop, total cost] for the cheapest offer.",
        [
            (
                "round",
                "B1",
                "Give the total cost as it is, with no rounding.",
                "Round the total cost to a whole number.",
            ),
            (
                "noshipping",
                "B2",
                "An offer with shipping None has free shipping, so its total is the price.",
                "Leave out the offers with shipping None, because their total is not known.",
            ),
            (
                "ties",
                "B3",
                "If two offers have the same total, return the one that comes first in the list.",
                "If two offers have the same total, return the one with the lower price before shipping.",
            ),
        ],
        """
    def best_deal(offers):
        best = None
        for shop, price, shipping in offers:
            if shipping is None:
                if NOSHIPPING_ALT:
                    continue
                shipping = 0
            total = price + shipping
            if (best is None or total < best[1]
                    or (TIES_ALT and total == best[1] and price < best[2])):
                best = (shop, total, price)
        shop, total, price = best
        return [shop, round(total) if ROUND_ALT else total]
    """,
        [
            ([["A", 20, 5], ["B", 22, 1]],),
            ([["Solo", 15, 0]],),
            ([["X", 9, 3], ["Y", 10, 4], ["Z", 8, 6]],),
            ([["Ace", 100, 10], ["Bit", 95, 20]],),
            ([["Mart", 7, 2], ["Shop", 6, 2]],),
            ([["C", 19.99, 4.5]],),
            ([["D", 12.3, 0], ["E", 14, 1]],),
            ([["F", 8.25, 1.5], ["G", 9.5, 1]],),
            ([["H", 30, None], ["I", 28, 5]],),
            ([["J", 10, None], ["K", 12, 1]],),
            ([["L", 50, None], ["M", 40, None], ["N", 45, 2]],),
            ([["O", 20, 5], ["P", 18, 7]],),
            ([["Q", 10, 2], ["R", 12, 0], ["S", 9, 3]],),
            ([["T", 5, 5], ["U", 4, 6], ["V", 6, 4]],),
            ([["W", 15, None], ["Y", 12, 3]],),
            ([["Z", 7.4, None], ["Zed", 6, 2.6]],),
        ],
    )
)

# ---------------------------------------------------------------- 16
TASKS.append(
    _task(
        "receipt_lines",
        "receipt_lines",
        "text formatting of a receipt",
        "Write a Python function receipt_lines(items) that takes a list of "
        "[name, quantity, unit price] entries and returns one text line per item "
        "with the name, the quantity and the line total, like 'Milk x2 3.50'.",
        [
            (
                "thousands",
                "B1",
                "Write a line total of 1000 or more with plain digits, like '1250.00'.",
                "Write a line total of 1000 or more with a comma for the thousands, like '1,250.00'.",
            ),
            (
                "order",
                "B3",
                "Keep the lines in the order of the input list.",
                "Sort the lines by item name, A to Z.",
            ),
            (
                "zeroqty",
                "B4",
                "An item with quantity 0 still gets a line.",
                "Leave out the items with quantity 0.",
            ),
        ],
        """
    def receipt_lines(items):
        rows = [it for it in items if not (ZEROQTY_ALT and it[1] == 0)]
        if ORDER_ALT:
            rows = sorted(rows, key=lambda it: it[0])
        lines = []
        for name, qty, price in rows:
            cents = round(price * 100) * qty
            whole = "%d" % (cents // 100)
            if THOUSANDS_ALT:
                whole = "{:,}".format(cents // 100)
            lines.append("%s x%d %s.%02d" % (name, qty, whole, cents % 100))
        return lines
    """,
        [
            ([["Milk", 2, 1.75]],),
            ([["Apple", 3, 0.5], ["Bread", 1, 2.25]],),
            ([],),
            ([["Pen", 10, 1.2], ["Tape", 1, 3.99]],),
            ([["Desk", 1, 250.0], ["Lamp", 2, 45.5]],),
            ([["Laptop", 1, 1250.0]],),
            ([["Chair", 12, 89.99]],),
            ([["Bike", 2, 640.0], ["Helmet", 1, 55.0]],),
            ([["Tea", 1, 4.0], ["Jam", 2, 3.1]],),
            ([["Rice", 1, 2.0], ["Oil", 1, 6.5], ["Salt", 3, 0.4]],),
            ([["Zip", 5, 1.0], ["Ace", 1, 9.99]],),
            ([["Cup", 0, 3.0], ["Dish", 2, 4.0]],),
            ([["Egg", 12, 0.25], ["Fig", 0, 1.1]],),
            ([["Gum", 0, 0.99]],),
            ([["Sofa", 1, 1499.0], ["Rug", 0, 80.0], ["Mat", 2, 12.5]],),
            ([["Yam", 0, 1.0], ["Kale", 4, 1.5]],),
        ],
    )
)

# ---------------------------------------------------------------- 17
TASKS.append(
    _task(
        "quarter_totals",
        "quarter_totals",
        "grouping sales by period",
        "Write a Python function quarter_totals(sales) that takes a list of "
        "[quarter, amount] sales, where quarter is 'Q1', 'Q2', 'Q3' or 'Q4', and "
        "returns a list of [quarter, total] pairs with the total sales of each "
        "quarter.",
        [
            (
                "round",
                "B1",
                "Give each total as it is, with no rounding.",
                "Round each total to a whole number.",
            ),
            (
                "order",
                "B3",
                "List the quarters in the order in which they first appear in the input.",
                "List the quarters in calendar order, Q1 to Q4.",
            ),
            (
                "empty",
                "B4",
                "Leave out a quarter that has no sales.",
                "List all four quarters, with a total of 0 for a quarter that has no sales.",
            ),
        ],
        """
    def quarter_totals(sales):
        totals = {}
        for quarter, amount in sales:
            totals[quarter] = totals.get(quarter, 0) + amount
        if EMPTY_ALT:
            for quarter in ("Q1", "Q2", "Q3", "Q4"):
                totals.setdefault(quarter, 0)
        quarters = sorted(totals) if ORDER_ALT else list(totals)
        return [[q, round(totals[q]) if ROUND_ALT else totals[q]] for q in quarters]
    """,
        [
            ([["Q1", 100], ["Q2", 200], ["Q3", 150], ["Q4", 50]],),
            ([["Q1", 10], ["Q1", 5], ["Q2", 7], ["Q3", 1], ["Q4", 2], ["Q4", 8]],),
            ([["Q1", 0], ["Q2", 40], ["Q3", 0], ["Q4", 60]],),
            ([["Q1", 2.5], ["Q2", 3], ["Q3", 9], ["Q4", 4], ["Q1", 1.5]],),
            ([["Q1", 1000], ["Q2", 1200], ["Q2", 300], ["Q3", 900], ["Q4", 1100]],),
            ([["Q1", 10.4], ["Q2", 20], ["Q3", 5], ["Q4", 1]],),
            ([["Q1", 3], ["Q2", 99.7], ["Q3", 4], ["Q4", 0.2]],),
            ([["Q1", 1.25], ["Q1", 1.5], ["Q2", 2], ["Q3", 3], ["Q4", 4]],),
            ([["Q3", 5], ["Q1", 7], ["Q4", 2], ["Q2", 9]],),
            ([["Q4", 10], ["Q3", 20], ["Q2", 30], ["Q1", 40]],),
            ([["Q2", 6], ["Q1", 6], ["Q3", 1], ["Q4", 1], ["Q2", 4]],),
            ([["Q1", 5], ["Q2", 8]],),
            ([],),
            ([["Q1", 12], ["Q1", 3]],),
            ([["Q3", 4.6], ["Q1", 2]],),
            ([["Q4", 9], ["Q2", 1.3]],),
        ],
    )
)

# ---------------------------------------------------------------- 18
TASKS.append(
    _task(
        "speeders",
        "speeders",
        "radar log",
        "Write a Python function speeders(readings, limit) that takes a list of "
        "[plate, speed] radar readings in km/h and returns the plates of the cars "
        "that drove faster than the limit, fastest first.",
        [
            (
                "decimals",
                "B1",
                "Compare the speeds exactly as measured, so 60.4 is faster than a limit of 60.",
                "Drop the decimals of each speed before comparing, so 60.4 counts as 60.",
            ),
            (
                "ties",
                "B3",
                "Readings with the same speed keep the order they have in the input list.",
                "Readings with the same speed are ordered by plate, A to Z.",
            ),
            (
                "repeat",
                "B4",
                "A car with several readings over the limit appears once for each of them.",
                "Each car appears only once, at the place of its fastest reading.",
            ),
        ],
        """
    def speeders(readings, limit):
        rows = []
        for plate, speed in readings:
            if DECIMALS_ALT:
                speed = int(speed)
            if speed > limit:
                rows.append((plate, speed))
        if TIES_ALT:
            rows.sort(key=lambda r: (-r[1], r[0]))
        else:
            rows.sort(key=lambda r: -r[1])
        plates = [plate for plate, speed in rows]
        if REPEAT_ALT:
            plates = list(dict.fromkeys(plates))
        return plates
    """,
        [
            ([["AB1", 72], ["CD2", 55], ["EF3", 90]], 60),
            ([["GH4", 50]], 50),
            ([], 80),
            ([["JK5", 101], ["LM6", 130], ["NP7", 99]], 100),
            ([["QR8", 61], ["ST9", 62]], 60),
            ([["A1", 60.4], ["B2", 70]], 60),
            ([["C3", 80.9], ["D4", 75]], 80),
            ([["G7", 91.2], ["H8", 91.8]], 90),
            ([["ZZ9", 75], ["AA1", 75]], 60),
            ([["M2", 88], ["K1", 88], ["P3", 95]], 80),
            ([["Y5", 70], ["X4", 70], ["W3", 70]], 65),
            ([["R1", 80], ["R1", 90]], 60),
            ([["S2", 100], ["T3", 95], ["S2", 85]], 70),
            ([["U4", 66], ["V5", 70], ["U4", 68]], 65),
            ([["B9", 72.6], ["A8", 72.1]], 70),
            ([["C7", 81.5], ["C7", 79.9], ["D6", 81.5]], 79),
        ],
    )
)

# ---------------------------------------------------------------- 19
TASKS.append(
    _task(
        "top_discounts",
        "top_discounts",
        "sale prices",
        "Write a Python function top_discounts(items) that takes a list of "
        "[name, old price, new price] entries and returns a list of "
        "[name, percent off] pairs, biggest percent off first.",
        [
            (
                "round",
                "B1",
                "Give each percent as a plain float, with no rounding.",
                "Round each percent to a whole number.",
            ),
            (
                "ties",
                "B3",
                "Items with the same percent off keep the order they have in the input list.",
                "Items with the same percent off are ordered by the amount of money saved, biggest saving first.",
            ),
            (
                "nodiscount",
                "B4",
                "List every item, also the ones whose price did not go down.",
                "Leave out the items whose price did not go down.",
            ),
        ],
        """
    def top_discounts(items):
        rows = []
        for name, old, new in items:
            if NODISCOUNT_ALT and new >= old:
                continue
            rows.append((name, 100 * (old - new) / old, old - new))
        if TIES_ALT:
            rows.sort(key=lambda r: (-r[1], -r[2]))
        else:
            rows.sort(key=lambda r: -r[1])
        return [[name, round(pct) if ROUND_ALT else pct] for name, pct, saved in rows]
    """,
        [
            ([["TV", 400, 300], ["Radio", 50, 45]],),
            ([["Sofa", 200, 100]],),
            ([],),
            ([["Cap", 20, 15], ["Hat", 40, 20], ["Tie", 10, 9]],),
            ([["Pan", 80, 60], ["Pot", 100, 90]],),
            ([["Bike", 250, 199]],),
            ([["Tent", 125, 99], ["Rope", 10, 9]],),
            ([["Oven", 250, 233], ["Sink", 100, 50]],),
            ([["Mug", 10, 8], ["Jug", 50, 40]],),
            ([["Cot", 100, 50], ["Bed", 300, 150], ["Rug", 80, 20]],),
            ([["Pen", 4, 3], ["Ink", 20, 15], ["Pad", 8, 6]],),
            ([["Lamp", 30, 30], ["Vase", 40, 20]],),
            ([["Desk", 100, 120], ["Chair", 60, 45]],),
            ([["Fork", 5, 5]],),
            ([["Kite", 250, 250], ["Ball", 125, 124]],),
            ([["Drum", 50, 40], ["Harp", 500, 400], ["Lute", 250, 251]],),
        ],
    )
)

# ---------------------------------------------------------------- 20
TASKS.append(
    _task(
        "timesheet",
        "timesheet",
        "work hours",
        "Write a Python function timesheet(entries) that takes a list of "
        "[name, minutes, kind] entries, where kind is 'work' or 'break', and "
        "returns a list of [name, hours] pairs with the hours each person worked.",
        [
            (
                "quarter",
                "B1",
                "Give the hours as a plain number, with no rounding.",
                "Round each person's hours to the nearest quarter of an hour.",
            ),
            (
                "order",
                "B3",
                "List the people in the order in which they first appear in the input.",
                "List the people by name, A to Z.",
            ),
            (
                "breaks",
                "B4",
                "Break entries are not working time, so leave them out.",
                "Breaks are paid, so count break entries as working time too.",
            ),
        ],
        """
    def timesheet(entries):
        minutes = {}
        for name, mins, kind in entries:
            if kind == "break" and not BREAKS_ALT:
                continue
            minutes[name] = minutes.get(name, 0) + mins
        names = sorted(minutes) if ORDER_ALT else list(minutes)
        out = []
        for name in names:
            total = minutes[name]
            if QUARTER_ALT:
                total = 15 * ((2 * total + 15) // 30)
            out.append([name, total / 60])
        return out
    """,
        [
            ([["Ann", 480, "work"]],),
            ([["Bea", 240, "work"], ["Bea", 225, "work"], ["Cal", 90, "work"]],),
            ([],),
            ([["Dan", 60, "work"], ["Eve", 45, "work"], ["Fay", 30, "work"]],),
            ([["Gus", 15, "work"], ["Gus", 15, "work"]],),
            ([["Hal", 456, "work"]],),
            ([["Ida", 132, "work"], ["Jo", 60, "work"]],),
            ([["Kim", 200, "work"], ["Kim", 121, "work"]],),
            ([["Zoe", 120, "work"], ["Amy", 180, "work"]],),
            ([["Tom", 60, "work"], ["Sam", 75, "work"], ["Tom", 30, "work"], ["Ray", 45, "work"]],),
            ([["Max", 480, "work"], ["Lea", 450, "work"]],),
            ([["Ned", 240, "work"], ["Ned", 30, "break"], ["Ned", 210, "work"]],),
            ([["Oda", 120, "work"], ["Pia", 135, "work"], ["Pia", 15, "break"]],),
            ([["Quin", 45, "break"], ["Quin", 435, "work"]],),
            ([["Wes", 300, "work"], ["Wes", 21, "break"], ["Abe", 60, "work"]],),
            ([["Yan", 30, "break"], ["Vic", 240, "work"], ["Yan", 240, "work"]],),
        ],
    )
)

# ---------------------------------------------------------------- 21
TASKS.append(
    _task(
        "biggest_rise",
        "biggest_rise",
        "daily price series",
        "Write a Python function biggest_rise(prices) that takes a list of daily "
        "closing prices and finds the biggest rise from one day to the next. It "
        "returns [day, rise], where day is the position in the list (counting "
        "from 0) of the day the price rose to.",
        [
            (
                "round",
                "B1",
                "Give the rise as a plain number, with no rounding.",
                "Round the rise to one decimal place.",
            ),
            (
                "short",
                "B2",
                "If the list has fewer than two prices, return None.",
                "If the list has fewer than two prices, return [0, 0].",
            ),
            (
                "ties",
                "B3",
                "If the same biggest rise happens more than once, return the first time.",
                "If the same biggest rise happens more than once, return the most recent time.",
            ),
        ],
        """
    def biggest_rise(prices):
        if len(prices) < 2:
            return [0, 0] if SHORT_ALT else None
        best_day = None
        best = None
        for day in range(1, len(prices)):
            rise = prices[day] - prices[day - 1]
            if best is None or rise > best or (TIES_ALT and rise == best):
                best_day, best = day, rise
        return [best_day, round(best, 1) if ROUND_ALT else best]
    """,
        [
            ([10, 12, 11, 15],),
            ([5, 6],),
            ([100, 90, 95, 97],),
            ([3, 3, 4],),
            ([20, 25, 24, 26, 27],),
            ([50, 49, 48, 48],),
            ([2, 4, 4, 7, 7],),
            ([9.99, 10.35],),
            ([5, 5.12, 5.2],),
            ([40.5, 41.26, 41.3],),
            ([],),
            ([7],),
            ([12.5],),
            ([1, 3, 2, 4],),
            ([10, 15, 20],),
            ([8, 6, 7, 5, 6],),
        ],
    )
)

# ---------------------------------------------------------------- 22
TASKS.append(
    _task(
        "days_of_stock",
        "days_of_stock",
        "inventory planning",
        "Write a Python function days_of_stock(items) that takes a list of "
        "[name, stock, daily use] entries and returns a list of [name, days] "
        "pairs, where days is how long the stock will last, with the item that "
        "runs out first at the top.",
        [
            (
                "whole",
                "B1",
                "Give the days as a plain number, so 9 units at 4 a day last 2.25 days.",
                "Give only the full days, so 9 units at 4 a day last 2 days.",
            ),
            (
                "unused",
                "B2",
                "Leave out an item whose daily use is 0.",
                "List an item whose daily use is 0 at the end, with None for its days.",
            ),
            (
                "ties",
                "B3",
                "Items that last equally long keep the order they have in the input list.",
                "Items that last equally long are ordered with the lower stock first.",
            ),
        ],
        """
    def days_of_stock(items):
        rows = []
        idle = []
        for name, stock, use in items:
            if use == 0:
                idle.append([name, None])
                continue
            rows.append((name, stock / use, stock))
        if TIES_ALT:
            rows.sort(key=lambda r: (r[1], r[2]))
        else:
            rows.sort(key=lambda r: r[1])
        out = [[name, int(days) if WHOLE_ALT else days] for name, days, stock in rows]
        if UNUSED_ALT:
            out.extend(idle)
        return out
    """,
        [
            ([["nails", 100, 10], ["screws", 40, 8]],),
            ([["tape", 12, 3]],),
            ([],),
            ([["ink", 30, 2], ["pens", 9, 3], ["pads", 50, 5]],),
            ([["flour", 20, 4], ["sugar", 6, 1]],),
            ([["soap", 9, 4]],),
            ([["rice", 7, 2], ["beans", 10, 1]],),
            ([["oil", 33, 10], ["salt", 1, 4]],),
            ([["wax", 5, 0], ["glue", 8, 2]],),
            ([["chalk", 0, 0]],),
            ([["foil", 6, 3], ["wrap", 10, 0], ["bags", 40, 0]],),
            ([["B", 20, 10], ["A", 10, 5]],),
            ([["cups", 30, 3], ["lids", 10, 1], ["forks", 4, 2]],),
            ([["x", 8, 2], ["y", 4, 1], ["z", 12, 3]],),
            ([["milk", 5, 2], ["eggs", 10, 4], ["tea", 3, 0]],),
            ([["jam", 9, 6], ["ham", 3, 2]],),
        ],
    )
)

# ---------------------------------------------------------------- 23
TASKS.append(
    _task(
        "bar_chart",
        "bar_chart",
        "text chart",
        "Write a Python function bar_chart(data) that takes a list of "
        "[label, value] pairs and returns a list of [label, bar] pairs for a "
        "text chart, where bar is a string with one '#' for each unit of the "
        "value, like '###' for 3.",
        [
            (
                "fraction",
                "B1",
                "Round a value with decimals to the nearest whole number of '#', so 2.6 gives '###'.",
                "Draw only the full units of a value with decimals, so 2.6 gives '##'.",
            ),
            (
                "order",
                "B3",
                "Keep the rows in the order of the input list.",
                "Put the row with the biggest value first, then the next biggest, and so on.",
            ),
            (
                "zero",
                "B4",
                "A row with value 0 stays in the chart with an empty bar.",
                "Leave out the rows with value 0.",
            ),
        ],
        """
    def bar_chart(data):
        rows = [[label, value] for label, value in data if not (ZERO_ALT and value == 0)]
        if ORDER_ALT:
            rows.sort(key=lambda r: -r[1])
        out = []
        for label, value in rows:
            n = int(value) if FRACTION_ALT else int(value + 0.5)
            out.append([label, "#" * n])
        return out
    """,
        [
            ([["tea", 3], ["jam", 1]],),
            ([["a", 5], ["b", 5], ["c", 2]],),
            ([],),
            ([["mon", 4.2], ["tue", 3.1]],),
            ([["solo", 7]],),
            ([["oak", 2.6], ["elm", 1]],),
            ([["x", 4.9]],),
            ([["hi", 3.7], ["lo", 0.8]],),
            ([["jan", 1], ["feb", 3], ["mar", 2]],),
            ([["p", 2], ["q", 6]],),
            ([["low", 1.2], ["mid", 2.4], ["top", 5]],),
            ([["won", 4], ["lost", 0]],),
            ([["nil", 0]],),
            ([["a", 3], ["b", 0], ["c", 0]],),
            ([["z", 0], ["y", 2.7]],),
            ([["k", 1.8], ["m", 2.9]],),
        ],
    )
)

# ---------------------------------------------------------------- 24
TASKS.append(
    _task(
        "sort_fractions",
        "sort_fractions",
        "parsing fraction strings",
        "Write a Python function sort_fractions(fractions) that takes a list of "
        "fraction strings like '3/4' and returns them sorted from smallest to "
        "largest.",
        [
            (
                "mixed",
                "B1",
                "Return each fraction as it is written in the input, so '7/4' stays '7/4'.",
                "Write a fraction above 1 as a mixed number, so '7/4' becomes '1 3/4'.",
            ),
            (
                "zerodiv",
                "B2",
                "Leave out a fraction with denominator 0, like '5/0'.",
                "Put a fraction with denominator 0 at the end of the list, because it stands for infinity.",
            ),
            (
                "ties",
                "B3",
                "Fractions with the same value keep the order they have in the input list.",
                "Fractions with the same value are ordered with the smaller denominator first.",
            ),
        ],
        """
    from fractions import Fraction


    def sort_fractions(fractions):
        rows = []
        infinite = []
        for text in fractions:
            num, den = (int(p) for p in text.split("/"))
            if den == 0:
                infinite.append(text)
                continue
            rows.append((num, den, text))
        if TIES_ALT:
            rows.sort(key=lambda r: (Fraction(r[0], r[1]), r[1]))
        else:
            rows.sort(key=lambda r: Fraction(r[0], r[1]))
        out = []
        for num, den, text in rows:
            if MIXED_ALT and num > den:
                text = "%d %d/%d" % (num // den, num % den, den)
            out.append(text)
        if ZERODIV_ALT:
            out.extend(infinite)
        return out
    """,
        [
            (["3/4", "1/2", "2/3"],),
            (["1/8"],),
            ([],),
            (["5/6", "1/6", "3/6", "2/6"],),
            (["9/10", "1/10", "1/3"],),
            (["7/4", "1/2"],),
            (["5/2", "4/3", "1/9"],),
            (["11/5"],),
            (["5/0", "1/2"],),
            (["1/0", "2/5", "3/0"],),
            (["7/0"],),
            (["2/4", "1/2"],),
            (["4/6", "1/3", "2/3"],),
            (["3/9", "2/6", "1/3"],),
            (["6/4", "3/2", "9/0"],),
            (["10/4", "5/2", "1/4"],),
        ],
    )
)

TASK_BY_ID = {t["id"]: t for t in TASKS}
