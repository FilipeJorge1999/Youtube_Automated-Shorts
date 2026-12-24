"""Self-checks for the logic that decides when and what to publish. Run: python test_make.py"""
import datetime as D
import make

U = D.UTC
make.lite_answered = lambda: False
# 09:00 Lisbon: UTC in winter, 08:00 UTC in summer; too close to the slot means the next day
assert make.next_slot(D.datetime(2026, 12, 24, 23, 50, tzinfo=U)) == D.datetime(2026, 12, 25, 9, tzinfo=U)
assert make.next_slot(D.datetime(2026, 12, 25, 1, 30, tzinfo=U)) == D.datetime(2026, 12, 25, 9, tzinfo=U)
assert make.next_slot(D.datetime(2026, 12, 25, 8, 45, tzinfo=U)) == D.datetime(2026, 12, 26, 9, tzinfo=U)
assert make.next_slot(D.datetime(2027, 7, 1, 2, 0, tzinfo=U)) == D.datetime(2027, 7, 1, 8, tzinfo=U)

now = D.datetime(2027, 1, 20, tzinfo=U)
plan = {"hooks": ["a", "b"], "hooks_since": "2027-01-01"}
ep = lambda h, v, day=5: {"hook_experiment": h, "date": f"2027-01-{day:02}T09:00+00:00", "stats": {"viewCount": v}}
old = {"hook_experiment": "a", "date": "2026-12-01T09:00+00:00", "stats": {"viewCount": 9999}}
assert make.pick_hook(plan, [old], now) == "a"  # videos from before the test don't count
assert make.pick_hook(plan, [ep("a", 1)], now) == "b"
full = [ep("a", 100)] * 4 + [ep("b", 300)] * 4
assert make.pick_hook(plan, full, now) == "b"
assert make.pick_hook(plan, full + [ep("a", 9999, 19)] * 9, now) == "b"  # too young to judge

two = {"hooks_since": "2027-01-01", "queue": {"g": ["t"]}, "series": [{"id": "e", "active": True, "weight": 2}, {"id": "g", "active": True, "weight": 1, "curated": True}]}
order = []
for _ in range(6):
    order.append(make.pick_series(two, [{"series": x, "date": "2027-01-02"} for x in order])["id"])
assert order.count("g") == 2 and "gg" not in "".join(order)
assert make.pick_series(two | {"queue": {}}, [{"series": "e", "date": "2027-01-02"}] * 9)["id"] == "e"  # no checked facts left: rest

s = {"id": "x", "style": ""}
make.llm_json = lambda *a, **k: {"topics": ["n1", 5, "q1"]}
plan = {"queue": {"x": ["q1"]}, "inbox_ideas": ["mine"]}
make.refill_queue(s, plan, [])
assert plan == {"queue": {"x": ["mine", "q1", "n1"]}}

sc = {"topic": "t", "sentences": ["um", "dois"], "headlines": ["1", "2"], "tags": ["t"]}
make.llm_json = lambda *a, **k: {**sc, "sentences": ["só uma"]}
assert make.edit_script(sc, s, "h") is sc  # a broken edit keeps the draft
make.llm_json = lambda *a, **k: {**sc, "sentences": ["UM", "dois"]}
assert make.edit_script(sc, s, "h")["sentences"][0] == "UM"
import base64, io, json
from PIL import Image
Image.new("RGB", (8, 8)).save(b := io.BytesIO(), "JPEG")
class R: ok = True; content = b.getvalue()
make.requests.get = lambda *a, **k: R
make.download = lambda url, path: url
C = lambda i: {"id": i, "src": "Pixabay", "kind": "video", "url": i, "thumb": "t"}
make.candidates = lambda q: {"a": [C("x"), C("y")], "b": [C("x"), C("z")], "better": [C("w")]}[q]
sc = {"topic": "t", "sentences": ["s0", "s1"], "headlines": ["h0", "h1"], "broll": ["a", "b"]}
replies = iter([{"scores": {"1": 9, "2": 3, "3": 5, "4": 2}, "queries": {"0": "", "1": "better"}}, {"scores": {"1": 8}, "queries": {}}])
make.gemini = lambda *a: {"text": json.dumps(next(replies))}
assert {i: v[1] for i, v in make.pick_media(sc, [0, 1]).items()} == {0: "x", 1: "w"}  # weak scene searches again
make.frame_jpg = lambda p: R.content
replies = iter([{"scores": {"1": 2, "2": 9, "3": 3, "4": 8, "5": 8}, "queries": {}}])
ai = make.pick_media(sc | {"ai_media": ["bad.mp4", "good.mp4"]}, [0, 1])
assert {i: v[1] for i, v in ai.items()} == {0: "x", 1: "good.mp4"}  # a wrong AI clip loses, a tie goes to ours
def down(*a): raise RuntimeError("no vision")
make.gemini = make.clip_judge = down
assert {i: v[1] for i, v in make.pick_media(sc, [0, 1]).items()} == {0: "x", 1: "z"}  # no vision: first unused
make.gemini = lambda *a: {"text": '{"scores": {"1": 9}, "queries": {}}'}
make.lite_answered = lambda: True
make.clip_judge = lambda sc, pools: {0: {"x": 10, "y": 30}, 1: {"z": 25}}
assert {i: v[1] for i, v in make.pick_media(sc, [0, 1]).items()} == {0: "y", 1: "z"}  # lite marks ignored, CLIP decides
print("ok")
