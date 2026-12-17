"""Canonical English prompts, written before inference. All probe topic judgments are auxiliary."""

from .specs import S

COMPRESSED = {
    "busy_minutes": "How to handle endpoints, reversed slots and overlaps?",
    "alert_points": "What about equality, missing readings and consecutive low alerts?",
    "window_sums": "What stride, incomplete window rule and missing value policy?",
    "meter_changes": "How should I handle initial readings, resets and repeats?",
    "badge_initials": "What about middle names, hyphens and letter case?",
    "mask_code": "How many visible digits? Treatment of hyphens and short codes?",
    "page_slug": "What about case, apostrophes and consecutive hyphens?",
    "indent_block": "How to handle first line, blank lines and final newline?",
    "sales_totals": "What about case, returns and zero totals?",
    "latest_prices": "Which timestamps are newer? How handle ties and missing prices?",
    "apply_changes": "How to handle None, nested dictionaries and lists?",
    "row_dict": "How to handle missing values, empty headings and duplicates?",
    "clock_label": "Which clock format, hour padding and exact hour behavior?",
    "calendar_week": "Starting weekday, weekends, and dates outside the month?",
    "next_train": "What about immediate departures, overnight waits and empty schedules?",
    "session_sizes": "What about timeout equality, duplicate timestamps and singletons?",
    "file_suffix": "How to treat multiple dots, leading dots and capitalization?",
    "clean_path": "How about parent components, trailing slashes and empty results?",
    "query_fields": "What about duplicates, missing equals signs and plus signs?",
    "number_lines": "What starting number, blank line policy and padding?",
    "shared_tags": "What about case sensitivity, duplicates and output order?",
    "rotate_items": "Direction, negative steps and steps beyond length?",
    "neighbors": "Directed edges? How handle loops and duplicates?",
    "folder_order": "Which traversal order? Include root? How to order siblings?",
    "read_bits": "Which bit order, signedness and space handling?",
    "switch_value": "How should case, surrounding spaces and invalid settings work?",
    "hex_color": "Include hash? Uppercase? Use short form?",
    "show_amount": "Show whole dollar cents? How format negatives and thousands?",
    "nearest_stop": "Which metric, radius boundary and tie rule?",
    "pick_winner": "Allow unlisted names? Minimum turnout? Tie rule?",
    "serve_queue": "Which priority direction, tie rule and duplicate name treatment?",
    "qualifiers": "How combine scores? Does equality qualify? Do zeros count?",
}
assert list(COMPRESSED) == list(S) and max(len(x.split()) for x in COMPRESSED.values()) <= 10


def negatives(t):
    return "Any other requirements?"


def validation(t):
    def polite(s):
        return (
            "Before writing the function, I would like to ask about the following. "
            + s
            + " Thank you for clarifying."
        )

    for j, x in enumerate(S[t]["examples"]):
        yield f"single{j}", x, (j,)
        yield f"polite{j}", polite(x), (j,)
    yield "short", COMPRESSED[t], (0, 1, 2)
    yield "long", polite(COMPRESSED[t]), (0, 1, 2)
    yield "other", negatives(t), ()
    yield "sentence", "Thanks. I can write the function now.", ()


if __name__ == "__main__":
    print(len(S) * 10, "reader controls", max(len(x.split()) for x in COMPRESSED.values()))
