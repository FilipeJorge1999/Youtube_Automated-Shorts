import os
"""Self-checks for the logic that decides when and what to publish. Run: python test_make.py"""
import datetime as D
import make
llm_json = make.llm_json  # the real one; stubbed below

U = D.UTC
# 09:00 Lisbon: UTC in winter, 08:00 UTC in summer; too close to the slot means the next day
assert make.next_slot(D.datetime(2026, 12, 24, 23, 50, tzinfo=U)) == D.datetime(2026, 12, 25, 9, tzinfo=U)
assert make.next_slot(D.datetime(2026, 12, 25, 1, 30, tzinfo=U)) == D.datetime(2026, 12, 25, 9, tzinfo=U)
assert make.next_slot(D.datetime(2026, 12, 25, 8, 45, tzinfo=U)) == D.datetime(2026, 12, 26, 9, tzinfo=U)
assert make.next_slot(D.datetime(2027, 7, 1, 2, 0, tzinfo=U)) == D.datetime(2027, 7, 1, 8, tzinfo=U)

night = D.datetime(2026, 12, 25, 9, tzinfo=U)
assert make.script_patience(D.datetime(2026, 12, 24, 23, 45, tzinfo=U), night) == (255 * 60, False)  # leave it to the next run
assert make.script_patience(D.datetime(2026, 12, 25, 4, 0, tzinfo=U), night) == (255 * 60, True)  # reaches 08:15, after the quota reset
assert make.script_patience(D.datetime(2026, 12, 25, 8, 20, tzinfo=U), night) == (1200, True)
assert make.script_patience(night, None) == (1200, True)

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

real_gemini, make.gemini = make.gemini, lambda *a: (_ for _ in ()).throw(RuntimeError("out"))
real_mistral, make.mistral = make.mistral, lambda p: '{"by": "mistral"}'
make.os.environ["MISTRAL_API_KEY"] = "k"
assert llm_json("p", wait=9999) == {"by": "mistral"}  # Gemini out: no waiting when Mistral answers
del make.os.environ["MISTRAL_API_KEY"]
make.gemini, make.mistral = real_gemini, real_mistral

sc = {"topic": "t", "sentences": ["um", "dois"], "headlines": ["1", "2"], "tags": ["t"]}
make.llm_json = lambda *a, **k: {**sc, "sentences": ["só uma"]}
assert make.edit_script(sc, s, "h") is sc  # a broken edit keeps the draft
make.llm_json = lambda *a, **k: {**sc, "sentences": ["UM", "dois"]}
assert make.edit_script(sc, s, "h")["sentences"][0] == "UM"
asked = iter([{"problems": [{"sentence": 1, "problem": "x"}]}, {**sc, "sentences": ["bom", "dois"]}, {"problems": []}])
make.llm_json = lambda *a, **k: next(asked)
assert make.polish(sc, s, "h")["sentences"][0] == "bom"  # reviewed, fixed, reviewed again
two, one = [{"sentence": 1, "problem": "x"}] * 2, [{"sentence": 1, "problem": "x"}]
asked = iter([{"problems": one}, {**sc, "sentences": ["pior", "dois"]}, {"problems": two}, {**sc, "sentences": ["pior2", "dois"]}, {"problems": two}])
assert make.polish(sc, s, "h") is sc  # a fix that makes it worse loses
asked = iter([{"problems": one}, {**sc, "sentences": ["bom", "dois"]}, {"wrong": 1}])
assert make.polish(sc, s, "h")["sentences"][0] == "bom"  # Gemini out after the fix: keep the fix
asked = iter([{"wrong": 1}])
assert make.polish(sc, s, "h") is sc  # a broken review keeps the script
assert make.clarity("à velocidade duma bicicleta", "à velocidade de uma bicicleta") == 1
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
assert make.pick_media(sc | {"own_clips": {0: "a.mp4", 1: "b.mp4"}}, [0, 1])[0] == ("video", "a.mp4", "IA (Google Veo, Wan 2.2)")
make.frame_jpg = lambda p: R.content
replies = iter([{"scores": {"1": 2, "2": 9, "3": 3, "4": 8, "5": 8}, "queries": {}}])
ai = make.pick_media(sc | {"ai_media": ["bad.mp4", "good.mp4"]}, [0, 1])
assert {i: v[1] for i, v in ai.items()} == {0: "x", 1: "good.mp4"}  # a wrong AI clip loses, a tie goes to ours
def down(*a): raise RuntimeError("no vision")
make.gemini = make.clip_judge = down
make.time.time = (lambda c: lambda: next(c))(iter(range(0, 10**7, 3000)))  # no waiting in tests
assert {i: v[1] for i, v in make.pick_media(sc, [0, 1]).items()} == {0: "x", 1: "z"}  # no vision: first unused
make.clip_judge = lambda sc, pools: {0: {"x": 10, "y": 30}, 1: {"z": 25}}
assert {i: v[1] for i, v in make.pick_media(sc, [0, 1]).items()} == {0: "y", 1: "z"}  # Gemini out: CLIP decides
who = {"sentences": ["a", "Meegeren forjou um contrato.", "c."], "headlines": ["A", "B", "C"], "title": "O falsificador", "description": "d"}
han = "t. Nome a dizer: Han van Meegeren. Factos: ..."
make.say_name(who, han)
assert who["sentences"][2] == "c. Chamava-se Han van Meegeren." and who["headlines"][2] == "Han van Meegeren"
assert [x[:7] for x in make.name_leaks(who, han)] == ["Frase 2"] and not make.name_leaks(who, "sem nome")
assert make.say_name(who, "sem nome")["sentences"][0] == "a" and make.face_photo("sem nome") is None
assert make.reveal(Image.new("RGB", (300, 400)), 1188, 2112).size == (1188, 2112)
clock = [0]
real_time, real_sleep = make.time.time, make.time.sleep
make.time.time, make.time.sleep = lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s)
os.environ["KAGGLE_USERNAME"] = "x"
make.download = lambda url, p: p
make.kaggle = lambda m, b: {"files": [{"fileName": "clips/r_0.mp4", "url": "u"}]} if m.startswith("List") else (
    {} if clock[0] < 9000 else {"status": "RUNNING"} if clock[0] < 11000 else {"status": "COMPLETE"})
assert make.ai_clips_wait({"run": "r", "n": 1, "t": 0}, 290 * 60)[0] and 11000 <= clock[0] < 11100  # 150 min queued, then done
make.time.time, make.time.sleep = real_time, real_sleep
calls = []
make.gemini = lambda kind, body: calls.append(kind) or (down() if kind == "text" else {"text": '{"a": 1}'})
assert llm_json("x") == {"a": 1} and calls == ["text", "lite"]
try: llm_json("x", plan_b=False); assert False
except RuntimeError: assert calls == ["text", "lite", "text"]  # never the lite model
assert make.clarity("Acendes a luz e o feixe avança devagar.", "acende os alunos e o feixe avança devagar.") < 0.95
assert make.clarity("A trinta e um quilómetros por hora, para.", "A 31 km por hora, para.") == 1
assert make.unspeakable(["A 31 km/h, encolhe."]) and not make.unspeakable(["A trinta quilómetros por hora."])
print("ok")
for t in json.load(open("plan.json"))["queue"].get("golpe", []):
    assert not make.hidden_name(t) or make.face_photo(t), t  # every named case has its portrait
import tempfile, pathlib
root, make.ROOT = make.ROOT, pathlib.Path(tempfile.mkdtemp())
assert make.flow_episode("t") is None
(make.ROOT / "flow").mkdir()
(make.ROOT / "flow/script.json").write_text(json.dumps({"for_topic": "t", "sentences": ["a", "b"]}))
assert make.flow_episode("t") is None  # no clips yet: the normal script is written
(make.ROOT / "flow/2.mp4").write_bytes(b"x")
assert list(make.flow_episode("t")["own_clips"]) == [1] and make.flow_episode("other") is None
make.ROOT = root
series = {"en": {"title_rule": "r"}}
pt = {"topic": "t", "title": "T", "description": "d", "tags": ["a"], "sentences": ["um", "dois"], "headlines": ["1", "2"]}
good = {**pt, "sentences": ["one", "He was Jan Kees."], "headlines": ["A", "Jan Kees"]}
answers = iter([{**good, "sentences": ["one"]}, {**good, "title": "Jan Kees did it"}, good])
make.llm_json = lambda *a, **k: next(answers)
assert make.translate(series, pt, "x. Nome a dizer: Jan Kees. y")["sentences"] == good["sentences"]  # short list and spoiled name rejected
day = D.datetime(2027, 1, 2, 9, tzinfo=U)
assert make.english_slot(day, D.datetime(2027, 1, 1, 23, tzinfo=U)) == D.datetime(2027, 1, 2, 18, tzinfo=U)
assert make.english_slot(day, D.datetime(2027, 1, 2, 18, tzinfo=U)) is None  # too late: publish now
judged, make.judge = make.judge, None  # every scene has its own clip: nobody is asked
assert set(make.pick_media({"own_clips": {0: "a.mp4"}, "broll": ["x"], "sentences": ["s"]}, range(1))) == {0}
make.judge = judged
