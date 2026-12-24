"""Three small charts with correct traces, and the drafts and placement records built from them."""
from anchoring import placements
from anchoring.drafts import build_records
from anchoring.models import draft_settings

DRAFTS = draft_settings()
PLACEMENT = placements.load_settings()

DIFFERENCE = {
    "family_id": "full-case-0097", "chart_type": "bar", "task": "difference",
    "parameters": {"elements": ["September", "October"]}, "labels": ["July", "August", "September", "October"],
    "values": [{"July": 37, "August": 48, "September": 8, "October": 7}, {"July": 37, "August": 38, "September": 8, "October": 17}],
    "question": "How many percentage points separate September and October? Give the positive difference.", "references": ["1", "9"],
}
RANKING = {
    "family_id": "full-case-0150", "chart_type": "bar", "task": "ranking", "parameters": {"rank": 2},
    "labels": ["2015", "2016", "2017", "2018"],
    "values": [{"2015": 7, "2016": 35, "2017": 10, "2018": 48}, {"2015": 7, "2016": 10, "2017": 35, "2018": 48}],
    "question": "Which period has the second-largest share?", "references": ["2016", "2017"],
}
COMPARISON = {
    "family_id": "full-case-0001", "chart_type": "pie", "task": "comparison", "parameters": {"elements": ["July", "August"]},
    "labels": ["July", "August", "September", "October"],
    "values": [{"July": 37, "August": 48, "September": 8, "October": 7}, {"July": 45, "August": 40, "September": 8, "October": 7}],
    "question": "Which period has the greater share: July or August?", "references": ["August", "July"],
}


def trace_for(family, view):
    values = family["values"][view]
    lines = "".join(f"- **{label}**: {value}%\n" for label, value in values.items())
    ref = family["references"][view]
    if family["task"] == "difference":
        a, b = sorted((values["September"], values["October"]), reverse=True)
        body = f"\nThe difference is {a} - {b} = {ref} percentage points.\n\nAnswer: {ref}"
    elif family["task"] == "ranking":
        order = ", ".join(sorted(values, key=values.get, reverse=True))
        body = f"\nFrom largest to smallest: {order}. The second-largest is {ref}.\n\nAnswer: {ref}"
    else:
        loser = "July" if ref == "August" else "August"
        body = f"\n{ref} ({values[ref]}%) is greater than {loser} ({values[loser]}%), so {ref} has the greater share.\n\nAnswer: {ref}"
    return lines + body


def images_for(families):
    return [{"image_id": f"{f['family_id']}-{v}", "family_id": f["family_id"], "view_index": v, "path": f"images/{f['family_id']}-{v}.png"}
            for f in families for v in (0, 1)]


FAMILIES = [DIFFERENCE, RANKING, COMPARISON]


def drafts():
    images = images_for(FAMILIES)
    traces = {i["image_id"]: {"raw_text": trace_for(f, i["view_index"])} for f in FAMILIES for i in images if i["family_id"] == f["family_id"]}
    return build_records(FAMILIES, images, traces, DRAFTS)


def built():
    """Drafts, trace analyses, and (placement records, comparisons, report)."""
    records, _, analyses = drafts()
    return records, analyses, placements.build_placements(records, {f["family_id"]: f for f in FAMILIES}, PLACEMENT)
