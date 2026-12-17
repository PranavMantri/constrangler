"""Work-note interventions; the tool protocol is identical for all arms."""
import json
import re

ARMS = tuple(f"D{i}" for i in range(9))
TOPICS = ["EVIDENCE", "HYPOTHESIS", "PLAN", "CHECK", "NEXT ACTION"]
GROUPS = ["EVIDENCE AND HYPOTHESIS", "PLAN AND NEXT ACTION", "CHECK"]


def rule(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "D0":
        return "Write a free-form work note explaining the action."
    text = "Cover all five topics meaningfully in every work note: evidence, hypothesis, plan, check, and next action. "
    fields = GROUPS if arm == "D7" else TOPICS
    labels = ", ".join(fields)
    if arm == "D5":
        text += "Write the note as a raw flat JSON object with nonempty string values and these required keys: " + labels + ". "
    elif arm in ("D3", "D8"):
        text += "Headings are optional. If used, put uppercase headings on their own lines followed by a colon. "
    else:
        text += "Use these required uppercase headings on their own lines followed by a colon, with nonempty text below each: " + labels + ". "
    if arm == "D4":
        text += "Nest EVIDENCE and HYPOTHESIS below a DIAGNOSIS parent and PLAN, CHECK and NEXT ACTION below an EXECUTION parent. Write each parent as a line starting with '## '. "
    elif arm != "D5":
        text += "Use a flat note without parent groups. "
    text += ("Present the topics in the listed sequence. " if arm in ("D2", "D8") else "Choose the order freely. ")
    text += ("Use only the named fields." if arm == "D6" else "Additional fields are allowed.")
    return text


def inspect_note(note, arm):
    """Mechanical measurements. Semantic coverage and unlabeled order need human coding."""
    matches = list(re.finditer(r"(?m)^([A-Z][A-Z ]*):[ \t]*$", note))
    labels = [m[1] for m in matches]
    body_ok = all(note[m.end():matches[i+1].start() if i+1 < len(matches) else None].strip()
                  for i, m in enumerate(matches))
    obj = None
    try:
        obj = json.loads(note)
    except ValueError:
        pass
    if isinstance(obj, dict):
        labels = list(obj)
        body_ok = all(isinstance(v,str) and v.strip() for v in obj.values())
    expected = GROUPS if arm == "D7" else TOPICS
    complete = all(labels.count(k) == 1 for k in expected)
    order = [k for k in labels if k in expected] == expected if complete else None
    parents = re.findall(r"(?m)^## (.+)$", note)
    nested = False
    if sorted(parents) == ["DIAGNOSIS","EXECUTION"]:
        chunks = re.split(r"(?m)^## (.+)$",note)
        children = dict(zip(chunks[1::2],chunks[2::2]))
        nested = all(set(re.findall(r"(?m)^([A-Z][A-Z ]*):[ \t]*$",children[p])) >= set(keys)
                     for p,keys in [('DIAGNOSIS',TOPICS[:2]),('EXECUTION',TOPICS[2:])])
    return dict(labels=len(labels),complete_labels=complete,order_observable=order,
                nonempty_labeled_fields=bool(labels and body_ok),nested_groups=nested,
                json_object=isinstance(obj,dict),extra_labels=len(set(labels)-set(expected)))
