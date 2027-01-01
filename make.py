#!/usr/bin/env python3
"""One run of the agent: stats -> Drive inbox -> pick series/topic -> script -> voice -> video -> YouTube -> Drive -> log.

Runs daily in GitHub Actions. Without Google OAuth env vars it only renders out/<file>.mp4 (local test).
"""
import base64, datetime, difflib, functools, io, json, os, pathlib, re, statistics, subprocess, time, zoneinfo
import numpy as np, requests
from urllib.parse import quote
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"
W, H, FPS, SR = 1080, 1920, 30, 24000
GEM = "https://generativelanguage.googleapis.com/v1beta/models/"
MAX_CHARS = 420  # ~30 s of narration: Shorts retention drops fast after that
FONT = os.environ.get("FONT", "/usr/share/fonts/opentype/inter/Inter-Black.otf")


# ---------- Gemini (free tier) ----------
def ranked_models(names, tts):
    """Gemini flash models of the kind, best first; Google retires names, so rank what exists today."""
    def key(n):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return ("lite" not in n, n.endswith("flash-latest"), float(v[1]) if v else 0, "preview" not in n and "exp" not in n)
    ok = [n for n in names if "flash" in n and ("tts" in n) == tts
          and not any(x in n for x in ("image", "audio", "live", "embed"))]
    return [n.removeprefix("models/") for n in sorted(ok, key=key, reverse=True)]


@functools.cache
def models(kind):
    if os.environ.get(f"GEMINI_{kind.upper()}_MODEL"):
        return [os.environ[f"GEMINI_{kind.upper()}_MODEL"]]
    r = requests.get(GEM, params={"pageSize": 1000}, timeout=60, headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "proxy")})
    r.raise_for_status()
    names = [m["name"] for m in r.json()["models"] if "generateContent" in m.get("supportedGenerationMethods", [])]
    ranked = [n for n in ranked_models(names, kind == "tts") if ("lite" in n) == (kind == "lite")]
    print(f"Gemini {kind} models:", ms := ranked[:4])
    return ms


def gemini(kind, body):
    """One pass over the Gemini models of the kind; an overloaded or rate-limited model hands over to the next."""
    if os.environ.get("FORCE_FALLBACK") == "true":  # test mode: pretend Gemini is out, exercise plan B
        raise RuntimeError("FORCE_FALLBACK")
    end = time.time() + 480  # a busy Gemini must not eat the run: the callers have a plan B
    for rnd in range(2):
        for m in list(models(kind)):  # one quick try each: an overloaded model hands over at once instead of being retried
            if time.time() > end:
                break
            try:
                r = requests.post(GEM + m + ":generateContent", json=body, timeout=100,
                                  headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "proxy")})
            except requests.RequestException as e:
                print(f"Gemini {m}: {type(e).__name__}")
                continue
            if r.ok:
                ms = models(kind)  # cached list: keep the model that worked first, so every sentence has the same voice
                ms.insert(0, ms.pop(ms.index(m)))
                print(f"Gemini {m}: ok")
                return r.json()["candidates"][0]["content"]["parts"][0]
            print(f"Gemini {m}: {r.status_code} {' '.join(r.text.split())[:160]}")
        if rnd == 0:
            time.sleep(30)
    raise RuntimeError(f"all Gemini {kind} models failed")


def gemini_wait(body, wait):
    """The good Gemini models only, retrying for up to `wait` seconds: worth the wait, plan B scripts are clearly weaker."""
    until = time.time() + wait
    while True:
        try:
            return gemini("text", body)["text"]
        except (RuntimeError, requests.RequestException, KeyError) as e:
            if time.time() + 900 > until:
                raise RuntimeError(f"good Gemini models still out: {e}")
            print("Gemini busy or out of quota, trying again in 15 min")
            time.sleep(900)


@functools.cache
def github_model_ids():
    """Chat models GitHub offers today, small/cheap first (they have the loosest free rate limits)."""
    try:
        r = requests.get("https://models.github.ai/catalog/models", timeout=60,
                         headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
        ids = [m["id"] for m in ok(r).json() if "text" in m.get("supported_output_modalities", ["text"])
               and not any(x in m["id"].lower() for x in ("embed", "image", "audio", "realtime", "whisper"))]
    except Exception as e:
        print("GitHub catalog failed:", e)
        ids = []
    rank = lambda i: (not i.startswith("openai/"), "mini" not in i, "nano" in i, i)
    ms = sorted(ids, key=rank)[:5] or ["openai/gpt-4.1-mini", "openai/gpt-4o-mini"]
    print("GitHub models:", ms)
    return ms


def github_models(prompt):
    """Free fallback LLM: GitHub Models, authorised by the workflow's own GITHUB_TOKEN (no extra key)."""
    if not os.environ.get("GITHUB_TOKEN"):
        raise RuntimeError("no GITHUB_TOKEN")
    for m in github_model_ids():
        try:
            r = requests.post("https://models.github.ai/inference/chat/completions", timeout=180,
                              headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"},
                              json={"model": m, "messages": [{"role": "user", "content": prompt}],
                                    "response_format": {"type": "json_object"}})
        except requests.RequestException as e:
            print(f"GitHub Models {m}: {type(e).__name__}"); continue
        if r.ok and "json" in r.headers.get("Content-Type", ""):
            print("script by GitHub Models", m)
            return r.json()["choices"][0]["message"]["content"]
        print(f"GitHub Models {m}: {r.status_code} {r.url} {r.text[:120]}")
    raise RuntimeError("all GitHub Models failed")


def mistral(prompt):
    """Free second strong LLM (Mistral's Experiment plan), for when free Gemini is overloaded or out of quota."""
    r = requests.post("https://api.mistral.ai/v1/chat/completions", timeout=180,
                      headers={"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"},
                      json={"model": "mistral-large-latest", "messages": [{"role": "user", "content": prompt}],
                            "response_format": {"type": "json_object"}})
    if not r.ok:
        raise RuntimeError(f"Mistral {r.status_code} {r.text[:160]}")
    print("Mistral: ok")
    return r.json()["choices"][0]["message"]["content"]


def parse_json(t):
    return json.loads(t[t.find("{"):t.rfind("}") + 1])  # tolerate ```json fences


def llm_json(prompt, wait=0, plan_b=True):
    """Good Gemini models, then Mistral, then waiting for Gemini if allowed; plan B (lite Gemini, GitHub Models) only after that."""
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json"}}
    tries = [lambda: gemini_wait(body, wait)]
    if os.environ.get("MISTRAL_API_KEY"):
        tries = [lambda: gemini("text", body)["text"], lambda: mistral(prompt)] + tries
    if plan_b:
        tries += [lambda: gemini("lite", body)["text"], lambda: github_models(prompt)]
    for fn in tries:
        try:
            return parse_json(fn())
        except (RuntimeError, ValueError, KeyError, requests.RequestException) as e:
            print("LLM failed:", e)
    raise RuntimeError("no LLM available")


def unspeakable(sentences):
    """Digits, % and km/h come out garbled in the voice; words do not."""
    return bool(re.search(r"[\d%/]", " ".join(sentences)))


def write_script(s, topic, ep, past, hook, wait=1200, plan_b=True):
    prompt = f"""Escreve o episódio {ep} de uma série de YouTube Shorts.
Regras da série: {s['style'].replace('{next}', str(ep + 1))}
Experiência de gancho atual: {hook}
Tema: {topic or 'escolhe tu um tema novo, muito viral, diferente destes já feitos: ' + '; '.join(past[-30:])}
Usa só factos bem estabelecidos. Título: {s['title_rule']}
Responde só JSON: {{"topic": str, "title": str, "description": "2 frases de gancho (as primeiras 125 letras contam)",
"tags": [5 palavras-chave], "sentences": [7 frases curtas, com números e unidades POR EXTENSO porque são lidas em voz alta ('trinta quilómetros por hora', nunca '30 km/h'), MÁXIMO {MAX_CHARS - 50} caracteres somando todas], "headlines": [7 textos curtos de 2-5 palavras para o ecrã, um por frase],
"visuals": [7 descrições EM INGLÊS (15-30 palavras) de um plano de vídeo vertical cinematográfico que mostre EXATAMENTE o que cada frase diz: sujeito, ação, cenário, luz; sem texto, logótipos nem pessoas famosas],
"broll": [7 pesquisas EM INGLÊS para vídeo de stock que mostre EXATAMENTE o que cada frase diz, cada uma "específica | mais geral", 1-3 palavras concretas e visíveis em cada lado, ex. "asteroid impact | meteor sky", "empty airport | airport terminal"]}}"""
    for _ in range(3):  # Shorts lose viewers fast: ask again until the script fits ~35 s of speech
        sc = llm_json(prompt, wait, plan_b)
        n = sum(len(x) for x in sc.get("sentences", []))
        if n <= MAX_CHARS and not unspeakable(sc.get("sentences", [])):
            break
        prompt += "\nNas frases escreve números e unidades por extenso." if n <= MAX_CHARS else f"\nA tua última versão tinha {n} caracteres nas frases. Reescreve com no máximo {MAX_CHARS - 50} caracteres no total."
    sc = polish(say_name(edit_script(sc, s, hook, topic), topic), s, hook, topic)
    # model output is untrusted; check everything used later so nothing can crash after the YouTube upload
    assert all(isinstance(sc.get(k), str) and sc[k] for k in ("topic", "title", "description")), sc
    assert isinstance(sc.get("tags"), list) and len(sc["sentences"]) == len(sc["headlines"]) >= 3, sc
    sc["title"] = sc["title"][:100]
    if not (isinstance(sc.get("broll"), list) and len(sc["broll"]) == len(sc["sentences"])):
        sc["broll"] = [None] * len(sc["sentences"])  # b-roll is optional: scenes fall back to the drawn background
    return sc


def hidden_name(topic):
    """Topics may carry "Nome a dizer: X.": who the story is about, revealed with a photo in the last sentence."""
    m = re.search(r"Nome a dizer: ([^.]+)\.", topic or "")
    return m and m[1]


def say_name(sc, topic):
    """The viewer must hear and read the name at the end."""
    if name := hidden_name(topic):
        if name not in sc["sentences"][-1]:
            sc["sentences"][-1] += f" Chamava-se {name}."
        sc["headlines"][-1] = name
    return sc


def name_leaks(sc, topic):
    """Places that give the name away before the last sentence."""
    if not (name := hidden_name(topic)):
        return []
    last = name.split()[-1].lower()
    early = {f"Frase {i}": x + " " + h for i, (x, h) in enumerate(zip(sc["sentences"][:-1], sc["headlines"]), 1)}
    early |= {"Título": sc.get("title", ""), "Descrição": sc.get("description", "")}
    return [f"{k}: diz o nome {name} antes do fim; troca-o por 'ele', 'este homem' ou o ofício (também no headline)." for k, x in early.items() if last in x.lower()]


def review_script(sc, topic=None, wait=0):
    """A first-time listener: what in this script is wrong, contradictory or unclear?"""
    said = "\n".join(f"{i}. {x}" for i, x in enumerate(sc["sentences"], 1))
    found = llm_json(f"""És um crítico exigente. Ouves este YouTube Short uma única vez, sem ver o título. Não o reescrevas: aponta só problemas REAIS que fariam alguém não perceber, ou rir-se do erro.
Verifica frase a frase:
- contradição com outra frase ou com a premissa (ex.: dizer que nada supera a luz e depois perguntar se eras mais rápido do que ela);
- afirmação falsa, ou exagerada ao ponto de ficar falsa (ex.: 'nenhum carro conseguia acelerar' quando só não podia passar um limite);
- palavras como 'ela', 'isso' ou 'a' sem se perceber a que se referem; relação de causa que não se entende;
- não se distingue o que é real do que é imaginado; frase estranha em português europeu falado;
- pormenor inventado, se o tema trouxer 'Factos:' (só esses factos são permitidos).
A premissa imaginária da série é aceite. {"O nome da pessoa só é revelado na última frase, de propósito: não é um problema ela ser 'ele' ou 'este homem' até lá. " if hidden_name(topic) else ""}Gostos pessoais e sugestões de estilo não são problemas. Se está tudo bem, devolve a lista vazia.
Tema: {topic or sc['topic']}
Frases:
{said}
Responde só JSON: {{"problems": [{{"sentence": número, "problem": "o que está mal e como se corrige, numa frase"}}]}}""", wait=wait, plan_b=False)["problems"]
    return [f"Frase {x['sentence']}: {x['problem']}" for x in found] + name_leaks(sc, topic)


def polish(sc, s, hook, topic=None):
    """Review and fix, up to twice; the version with the fewest problems wins. A failed review never blocks an episode."""
    end = time.time() + 1800  # shared by all the calls: the run still has to make the video
    best = None
    try:
        for turn in range(3):
            problems = review_script(sc, topic, end - time.time())
            print(f"review {turn + 1}:", problems or "ok")
            if best is None or len(problems) < best[0]:
                best = len(problems), sc
            if not problems or turn == 2:
                break
            fixed = edit_script(sc, s, hook, topic, problems, end - time.time())
            if fixed is sc:
                break
            sc = say_name(fixed, topic)
    except Exception as e:
        print("review skipped:", e)
        return sc  # a fix nobody could check again still beats the version with known problems
    return best[1]


def edit_script(sc, s, hook, topic=None, problems=(), wait=1800):
    """Second LLM pass: wrong facts, weak opening, Brazilian wording. Any problem keeps the first draft."""
    # shortcut: the editor checks facts from memory, not live search; add a grounded pass if a wrong fact ever ships.
    try:
        new = llm_json(f"""És o editor exigente de uma série de YouTube Shorts. Corrige este guião e devolve o MESMO JSON completo, com as mesmas chaves e o mesmo número de elementos em cada lista.
1. Factos: confirma cada número e afirmação. O que for falso, exagerado ou duvidoso, troca por um facto certo sobre o mesmo tema.
2. Frase 1: tem de prender em 2 segundos, no máximo 9 palavras, e seguir esta regra: {hook}
3. Clareza acima de tudo: alguém de 12 anos, que ouve uma só vez e não leu o título, tem de perceber a ideia até à frase 2 e porque é que cada frase vem depois da anterior. Se o guião for uma lista de factos ou números soltos, reescreve-o como uma história. Corta frases vagas.
4. Português europeu natural para ser lido em voz alta; nas frases, números e unidades por extenso ('trinta quilómetros por hora', nunca '30 km/h').
5. Cada frase tem de falar de algo concreto que se possa FILMAR (um sítio, objeto, astro, pessoa a fazer algo); reescreve as abstratas. headlines, visuals e broll têm de mostrar exatamente a frase da mesma posição.
{"6. Um crítico encontrou estes problemas. Corrige-os todos, sem criar outros e sem mexer nas frases que estão bem: " + " | ".join(problems) if problems else ""}
Regras da série: {s['style']}
Tema pedido: {topic or sc['topic']}
Máximo {MAX_CHARS - 50} caracteres somando as frases.
Guião: {json.dumps(sc, ensure_ascii=False)}""", wait=wait, plan_b=False)  # lite models broke facts when editing
        n = len(sc["sentences"])
        assert all(isinstance(new.get(k), type(v)) and new[k] for k, v in sc.items() if v), "missing keys"
        assert all(len(new[k]) == n and all(isinstance(x, str) and x for x in new[k]) for k in ("sentences", "headlines")), "list lengths"
        assert sum(map(len, new["sentences"])) <= MAX_CHARS, "too long"
        assert not unspeakable(new["sentences"]) or unspeakable(sc["sentences"]), "digits in the spoken text"
        print("edited opening:", sc["sentences"][0], "->", new["sentences"][0])
        return new
    except Exception as e:
        print("editor pass skipped:", e)
        return sc


def pcm_from_file(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(SR), "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16)


def trim(a):
    """Cut leading/trailing silence but keep soft word edges (s, f, breaths), then fade to avoid clicks."""
    loud = np.flatnonzero(np.abs(a.astype(np.int32)) > 0.03 * np.abs(a.astype(np.int32)).max()) if len(a) else []
    if not len(loud):
        return a
    a = a[max(0, loud[0] - int(SR * 0.12)):loud[-1] + int(SR * 0.25)].astype(np.float32)
    f = min(len(a) // 2, int(SR * 0.015))
    a[:f] *= np.linspace(0, 1, f); a[len(a) - f:] *= np.linspace(1, 0, f)
    return a.astype(np.int16)


def gemini_tts(s, text):
    def say(prompt):
        part = gemini("tts", {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": s["voice"]}}}}})
        return trim(np.frombuffer(base64.b64decode(part["inlineData"]["data"]), np.int16))  # 24 kHz s16 mono

    # "Say ...: <text>" is Gemini's documented style form; the colon separates direction from what is read
    a = say(f"Say {s['voice_style']}: {text}")
    if too_long(a, text):  # the model read the direction aloud: redo without it
        a = say(text)
    if too_long(a, text):
        raise RuntimeError(f"Gemini TTS audio too long for: {text}")
    return a


def too_long(a, text):
    return len(a) / SR > len(text) / 9 + 1.5  # normal speech is ~14 chars/s; extra spoken words push it far past this


def piper_tts(s, text):
    v = s["piper_voice"]  # e.g. pt_PT-tugão-medium
    vdir, wav = OUT / "voices", OUT / "piper.wav"
    model = vdir / f"{v}.onnx"
    if not model.exists():  # piper's own downloader crashes on non-ASCII voice names, so fetch with a quoted URL
        lang, name, q = v.split("-")
        base = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang.split('_')[0]}/{lang}/{quote(name)}/{q}/{quote(v)}"
        vdir.mkdir(parents=True, exist_ok=True)
        for ext in (".onnx.json", ".onnx"):  # model last: its presence means the download completed
            r = requests.get(base + ext, timeout=300)
            ok(r)
            (vdir / f"{v}{ext}").write_bytes(r.content)
    subprocess.run(["python", "-m", "piper", "-m", model, "-f", wav], input=text.encode(), check=True)
    return trim(pcm_from_file(wav))


@functools.cache
def omnivoice_model(ref, ref_text):
    import torch
    from omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    return m, m.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text)


def omnivoice_tts(s, text):
    # shortcut: OmniVoice weights are CC-BY-NC (non-commercial); switch plan.json "tts" to "gemini" once the channel is monetised
    import torch
    m, prompt = omnivoice_model(s["omnivoice_ref"], s["omnivoice_ref_text"])
    best = None
    for seed in (7, 8, 9, 10):  # same voice clone and seeds every episode: a steady voice
        torch.manual_seed(seed)
        a = m.generate(text=text, voice_clone_prompt=prompt, language="pt", speed=s.get("omnivoice_speed"))[0]
        a = trim((np.clip(a, -1, 1) * 32767).astype(np.int16))
        try:
            heard = hear(a)
        except Exception as e:  # the check is a bonus, never block an episode
            print("diction check skipped:", e)
            return a
        score = clarity(text, heard)
        print(f"diction {score:.2f} seed {seed}: {text} -> {heard}")
        if not best or score > best[0]:
            best = score, a
        if score >= 0.95:
            break
    return best[1]


@functools.cache
def asr_model():
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", "openai/whisper-small")


def hear(a):
    return asr_model()({"raw": a.astype(np.float32) / 32768, "sampling_rate": SR},
                       generate_kwargs={"language": "pt", "task": "transcribe"})["text"].strip()


NUMBERS = set("""um uma dois duas três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezasseis dezassete dezoito
dezanove vinte trinta quarenta cinquenta sessenta setenta oitenta noventa cem cento duzentos duzentas trezentos trezentas
quatrocentos quatrocentas quinhentos quinhentas seiscentos seiscentas setecentos setecentas oitocentos oitocentas novecentos
novecentas mil milhão milhões km kmh quilómetro quilómetros quilômetro quilômetros e""".split())


def clarity(text, heard):
    """0-1: how much of the sentence a listener gets. Numbers are left out, the recogniser writes them as digits."""
    # "duma" and "de uma" sound the same
    norm = lambda t: "".join(w for w in re.findall(r"[^\W\d_]+", re.sub(r"\bdum(as?)?\b", "de", t.lower())) if w not in NUMBERS)
    return difflib.SequenceMatcher(None, norm(text), norm(heard), autojunk=False).ratio()


@functools.cache
def kokoro_model():
    import torch
    if not hasattr(torch.jit, "script"):  # dropped by new torch, but a Kokoro dependency still decorates with it; it only adds speed
        torch.jit.script = lambda f: f
    from kokoro import KPipeline
    return KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")


def kokoro_tts(s, text):
    """English voice, Apache 2.0: free for a monetised channel too."""
    a = np.concatenate([np.asarray(x.audio) for x in kokoro_model()(text, voice=s["kokoro_voice"], speed=s.get("kokoro_speed", 1))])
    return trim((np.clip(a, -1, 1) * 32767).astype(np.int16))


TTS = {"omnivoice": omnivoice_tts, "gemini": gemini_tts, "piper": piper_tts, "kokoro": kokoro_tts}


# ---------- audio ----------
def build_voice(s, sentences):
    """Returns voice track, [(start,end)] seconds per sentence, tts engine used."""
    first = s.get("tts", "gemini")
    for engine in [first] + [e for e in s.get("tts_fallback", ("omnivoice", "gemini", "piper")) if e != first]:
        try:  # one voice per video: if an engine fails anywhere, re-voice everything with the next one
            clips = [TTS[engine](s, x) for x in sentences]
            break
        except Exception as e:
            print(f"{engine} TTS failed, trying the next engine:", e)
    else:
        raise RuntimeError("every TTS engine failed")
    rms = lambda a: np.sqrt(np.mean(a.astype(np.float32) ** 2)) or 1
    # fixed speech level for every engine, so the music sits at the same distance under any voice
    clips = [np.clip(a * (VOICE_RMS / rms(a)), -32767, 32767).astype(np.int16) for a in clips]
    parts, spans, t = [np.zeros(SR // 10, np.int16)], [], 0.1  # speak at once: viewers swipe in the first second
    for a in clips:
        spans.append((t, t + len(a) / SR))
        parts += [a, np.zeros(int(SR * 0.3), np.int16)]
        t += len(a) / SR + 0.3
    parts.append(np.zeros(int(SR * 0.3), np.int16))  # short tail: Shorts loop, dead air loses the replay
    return np.concatenate(parts), spans, engine


VOICE_RMS = 2600  # about -22 dBFS while speaking


def music(seconds):
    """Original pad Am-F-C-G at 96 bpm + soft kick, nothing copyrighted."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    chord_len = 4 * 60 / 96
    for i, root in enumerate([220.0, 174.61, 261.63, 196.0] * int(seconds / chord_len / 4 + 1)):
        a, b = int(i * chord_len * SR), min(n, int((i + 1) * chord_len * SR))
        if a >= n:
            break
        tt = t[a:b] - t[a]
        env = np.minimum(1, tt / 0.6) * np.minimum(1, (chord_len - tt) / 0.6)
        out[a:b] += env * sum(np.sin(2 * np.pi * root * r * tt) for r in (1, 1.26, 1.5, 0.5, 2, 3)) / 6  # 2x and 3x partials: audible on phone speakers
    beat = (t % (60 / 96))
    out += 0.6 * np.sin(2 * np.pi * 55 * beat) * np.exp(-beat * 18)
    return (out / np.abs(out).max() * 20000).astype(np.int16)


# ---------- video ----------
def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def font(size):
    return ImageFont.truetype(FONT, size)


def text_img(text, size, color, width=960, stroke=8):
    f, words, lines = font(size), text.split(), [""]
    for w in words:  # greedy wrap
        cand = (lines[-1] + " " + w).strip()
        if f.getlength(cand) > width and lines[-1]:
            lines.append(w)
        else:
            lines[-1] = cand
    lh = int(size * 1.15)
    img = Image.new("RGBA", (width + 2 * stroke + 40, lh * len(lines) + 2 * stroke + 40))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((img.width // 2, 20 + stroke + i * lh), ln, font=f, fill=color, anchor="ma",
               stroke_width=stroke, stroke_fill=(10, 10, 25))
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    shadow.putalpha(img.getchannel("A").filter(ImageFilter.GaussianBlur(10)).point(lambda v: v * 0.6))
    shadow.alpha_composite(img)
    return shadow


def background(s, seed):
    rng = np.random.default_rng(seed)
    a, b = np.array(hexrgb(s["bg"][0])), np.array(hexrgb(s["bg"][1]))
    y = np.linspace(0, 1, int(H * 1.1))[:, None, None]
    img = np.broadcast_to(a * (1 - y) + b * y, (int(H * 1.1), int(W * 1.1), 3)).copy()
    cy, cx = rng.uniform(0.25, 0.75) * img.shape[0], rng.uniform(0.2, 0.8) * img.shape[1]
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    glow = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 380 ** 2))[..., None]
    img += glow * np.array(hexrgb(s["color"])) * 0.35
    for _ in range(260):  # stars
        y0, x0 = rng.integers(0, img.shape[0] - 3), rng.integers(0, img.shape[1] - 3)
        img[y0:y0 + 3, x0:x0 + 3] = rng.uniform(150, 255)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def download(url, path):
    path.write_bytes(ok(requests.get(url, timeout=300)).content)
    return path


# Each source lists candidates {id, src, kind, url, thumb}, best first; pick_media() looks at the thumbnails and chooses.
def pexels(query):
    if not os.environ.get("PEXELS_API_KEY"):
        return []
    r = requests.get("https://api.pexels.com/videos/search", timeout=60, headers={"Authorization": os.environ["PEXELS_API_KEY"]},
                     params={"query": query, "orientation": "portrait", "per_page": 8})
    out = []
    for v in ok(r).json().get("videos", []):
        files = [f for f in v["video_files"] if f.get("width") and f["height"] > f["width"] and f["width"] >= 720]
        if files:
            f = min(files, key=lambda f: (f["width"] < 1080, f["width"]))  # smallest file that is still full HD
            out.append({"id": f"pexels{v['id']}", "src": "Pexels", "kind": "video", "url": f["link"], "thumb": v["image"]})
    return out[:4]


def relevant(hits, query):
    """Pixabay ranks by popularity, not by the scene: keep hits whose tags share a query word, best match first."""
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 2}
    score = lambda h: len(words & set(re.findall(r"[a-z]+", h.get("tags", "").lower())))
    return sorted([h for h in hits if score(h)], key=score, reverse=True)


def pixabay(query):
    if not os.environ.get("PIXABAY_API_KEY"):
        return []
    k = {"key": os.environ["PIXABAY_API_KEY"], "q": query[:100], "safesearch": "true", "per_page": 20}
    vids, pics = [], []
    for h in relevant(ok(requests.get("https://pixabay.com/api/videos/", params=k, timeout=60)).json().get("hits", []), query):
        files = [v for v in h["videos"].values() if v.get("url") and v.get("width", 0) >= 960]
        if files:
            f = min(files, key=lambda f: (f["width"] < 1080, f["width"]))
            vids.append({"id": f"pixabay{h['id']}", "src": "Pixabay", "kind": "video", "url": f["url"],
                         "thumb": h["videos"]["tiny"].get("thumbnail") or f.get("thumbnail")})
    for h in relevant(ok(requests.get("https://pixabay.com/api/", params=k | {"image_type": "photo", "orientation": "vertical"},
                                      timeout=60)).json().get("hits", []), query):
        pics.append({"id": f"pixabay{h['id']}", "src": "Pixabay", "kind": "image", "url": h["largeImageURL"], "thumb": h["webformatURL"]})
    return vids[:4] + pics[:2]


def nasa(query):
    """NASA image library: public domain, no key. Mostly useful for space topics; empty results elsewhere."""
    items = ok(requests.get("https://images-api.nasa.gov/search", params={"q": query, "media_type": "image"},
                            timeout=60)).json()["collection"]["items"]
    return [{"id": f"nasa{it['data'][0]['nasa_id']}", "src": "NASA", "kind": "image", "url": None,
             "thumb": it["links"][0]["href"].replace("http://", "https://")} for it in items[:2] if it.get("links")]


def nasa_url(c):
    nid = c["id"].removeprefix("nasa")
    hrefs = [x["href"] for x in ok(requests.get(f"https://images-api.nasa.gov/asset/{quote(nid)}", timeout=60)).json()["collection"]["items"]]
    return next(h for suf in ("~large.jpg", "~orig.jpg", "~medium.jpg") for h in hrefs if h.endswith(suf)).replace("http://", "https://")


# ---------- AI clips (Wan2GP on Kaggle's free GPU) ----------
def kaggle(method, body):
    r = requests.post("https://api.kaggle.com/v1/kernels.KernelsApiService/" + method, json=body, timeout=120,
                      headers={"Authorization": f"Bearer {os.environ['KAGGLE_API_TOKEN']}"})
    return ok(r).json()


def ai_clips_start(sc, style):
    """Starts one Kaggle GPU job that renders a clip per scene; returns a handle, or None (stock media then)."""
    if not (os.environ.get("KAGGLE_API_TOKEN") and os.environ.get("KAGGLE_USERNAME")):
        return None
    prompts = [v or (b or "").split("|")[0] for v, b in zip(sc.get("visuals") or [None] * len(sc["sentences"]), sc["broll"])]
    prompts = [f"{p.strip()}, {style}, vertical video" if p and p.strip() else f"abstract soft light, {style}" for p in prompts]
    run = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d%H%M")
    text = (ROOT / "kaggle" / "wan2gp_job.py").read_text().replace('"RUN_ID"', json.dumps(run)).replace(
        "PROMPTS = []", f"PROMPTS = {json.dumps(prompts)}")
    try:
        r = kaggle("SaveKernel", {"slug": f"{os.environ['KAGGLE_USERNAME']}/eses-clips", "newTitle": "eses-clips",
                                  "text": text, "language": "python", "kernelType": "script", "isPrivate": True,
                                  "enableGpu": True, "enableInternet": True, "machineShape": "NvidiaTeslaT4"})
        if r.get("error"):
            raise RuntimeError(r["error"])
    except Exception as e:  # AI clips are a bonus: never block an episode
        print("AI clips not started:", e)
        return None
    print("AI clips started:", run, prompts)
    return {"run": run, "n": len(prompts), "t": time.time()}


def ai_clips_wait(job, until):
    """Waits for the Kaggle job, downloads finished clips. Returns [path or None] per scene."""
    if not job:
        return []
    who = {"userName": os.environ["KAGGLE_USERNAME"], "kernelSlug": "eses-clips"}
    seen_running, running_since = False, None
    while time.time() < until and time.time() - (running_since or time.time()) < 80 * 60:  # queueing for a GPU can take hours
        try:
            st = kaggle("GetKernelSessionStatus", who).get("status") or "QUEUED"  # the API leaves out its zero value, QUEUED
        except Exception as e:
            print("Kaggle status failed:", e)
            st = ""
        seen_running |= st in ("QUEUED", "RUNNING")
        if st == "RUNNING" and not running_since:
            running_since = time.time()
            print(f"Kaggle job running after {(running_since - job['t']) / 60:.0f} min in the queue")
        if st and st not in ("QUEUED", "RUNNING") and (seen_running or time.time() - job["t"] > 300):
            print("Kaggle job:", st)
            break
        time.sleep(60)
    out = [None] * job["n"]
    try:
        res = kaggle("ListKernelSessionOutput", who)
        if not any(f.get("fileName", "").startswith(f"clips/{job['run']}_") for f in res.get("files", [])):
            print("Kaggle log ends with:", str(res.get("log"))[-1500:])
        for f in res.get("files", []):
            m = re.fullmatch(rf"clips/{job['run']}_(\d+)\.mp4", f.get("fileName", ""))  # this run only, never an old episode's
            if m and int(m[1]) < job["n"]:
                out[int(m[1])] = download(f["url"], OUT / f"ai{m[1]}.mp4")
    except Exception as e:
        print("AI clips download failed:", e)
    print("AI clips:", sum(x is not None for x in out), "/", job["n"])
    return out


def candidates(query):
    """Stock media for one scene from every source; query is "specific | broader"."""
    out = {}
    for q in [x.strip() for x in (query or "").split("|") if x.strip()]:
        for src in (pexels, pixabay, nasa):
            try:
                for c in src(q):
                    out.setdefault(c["id"], c)
            except Exception as e:
                print(f"b-roll {src.__name__} '{q}' failed: {e}")
    return list(out.values())[:12]


def flow_episode(topic):
    """An episode prepared by hand in flow/: script.json plus clips made in Google Flow, named by scene (1.mp4 = first)."""
    try:
        sc = json.loads((ROOT / "flow" / "script.json").read_text())
    except OSError:
        return None
    clips = {i: p for i in range(len(sc["sentences"])) if (p := ROOT / "flow" / f"{i + 1}.mp4").is_file()}
    return sc | {"own_clips": clips} if clips and sc.pop("for_topic") == topic else None


def frame_jpg(path):
    """A frame from 2 s into a local clip, as JPEG bytes."""
    return subprocess.run(["ffmpeg", "-v", "error", "-ss", "2", "-i", str(path), "-frames:v", "1", "-f", "mjpeg", "-"],
                          capture_output=True, check=True).stdout


def thumb(c):
    """Small RGB image of a candidate, or None."""
    try:
        raw = frame_jpg(c["path"]) if "path" in c else ok(requests.get(c["thumb"], timeout=30)).content
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((384, 384))
        return img
    except Exception as e:
        print("thumbnail skipped:", c["id"], str(e)[:150])


def clip_judge(sc, pools):
    """Offline visual check when Gemini is out: CLIP compares each thumbnail with the English shot description."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name), CLIPProcessor.from_pretrained(name)
    out = {}
    for i, pool in pools.items():
        imgs = [(c["id"], im) for c in pool if (im := thumb(c))]
        text = (sc.get("visuals") or sc["broll"])[i] or sc["topic"]
        if imgs:
            with torch.no_grad():
                x = proc(text=[text], images=[im for _, im in imgs], return_tensors="pt", padding=True, truncation=True)
                out[i] = {cid: round(v, 1) for (cid, _), v in zip(imgs, model(**x).logits_per_image[:, 0].tolist())}
    return out


def judge(sc, pools):
    """Gemini looks at the thumbnails and scores each one against its sentence. Returns {scene: (scores by id, better query)}."""
    parts, ids = [], {}
    for i, pool in pools.items():
        parts.append({"text": f"\nCENA {i}. Frase narrada: {sc['sentences'][i]} Texto no ecrã: {sc['headlines'][i]}"})
        for c in pool:
            if not (img := thumb(c)):
                continue
            img.save(buf := io.BytesIO(), "JPEG", quality=75)
            n = str(len(ids) + 1)
            ids[n] = (i, c["id"])
            parts += [{"text": f"Imagem {n} ({'vídeo' if c['kind'] == 'video' else 'foto'}):"},
                      {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}]
    parts.append({"text": f"""
És o montador de um Short sobre "{sc['topic']}". Dá a cada imagem uma nota de 0 a 10: quanto mostra o que a frase da SUA cena diz, para quem vê sem som.
10 = mostra exatamente o sujeito e a ação da frase. 6 = mostra o sujeito certo. 3 = só o ambiente. 0 = outra coisa, contradiz a frase, ou tem texto ou marcas de água.
Com notas parecidas, prefere vídeo a foto.
Para cada cena, escreve também "query": uma pesquisa EM INGLÊS melhor para banco de vídeo, 1-3 palavras concretas e visíveis.
Responde só JSON: {{"scores": {{"1": nota, ...}}, "queries": {{"número da cena": "query", ...}}}}"""})
    # no lite models here: they mixed up the scenes; the CLIP check does better
    r = parse_json(gemini_wait({"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json"}}, 2700))
    out = {i: ({}, str(r.get("queries", {}).get(str(i), ""))) for i in pools}
    for n, v in r["scores"].items():
        if n in ids:
            out[ids[n][0]][0][ids[n][1]] = float(v)
    return out


def pick_media(sc, scenes):
    """Best matching stock media per scene: {scene: (kind, path, source)}. A missing scene gets the drawn background."""
    own = sc.get("own_clips") or {}  # chosen by a person: no judging
    scenes = [i for i in scenes if i not in own]
    pools = {i: candidates(sc["broll"][i]) for i in scenes}
    for i, p in enumerate(sc.get("ai_media") or []):  # our AI clip goes first: it wins ties, but not if it came out wrong
        if p and i in pools:
            pools[i].insert(0, {"id": f"ai{i}", "src": "IA (Wan 2.2)", "kind": "video", "path": p})
    scores = {i: {} for i in scenes}
    try:
        weak = {i: pools[i] for i in scenes}
        for rnd in range(2 if weak else 0):  # scenes without a good match get one more search, with the query Gemini suggests
            for i, (sco, q) in judge(sc, weak).items():
                scores[i].update(sco)
                if rnd == 0 and max(sco.values(), default=0) < 7 and q:
                    print(f"scene {i}: best match {max(sco.values(), default=0)}, searching again: {q}")
                    pools[i] += (new := [c for c in candidates(q) if c["id"] not in {x["id"] for x in pools[i]}])
                    weak[i] = new
                else:
                    weak.pop(i)
            if not any(weak.values()):
                break
    except Exception as e:
        print("Gemini visual check failed, using CLIP:", e)
        try:
            for i, sco in clip_judge(sc, pools).items():
                scores[i] = sco  # one scale per scene: never mix with Gemini's marks
        except Exception as e:  # keep the tag-based order
            print("visual check skipped:", e)
    out, used = {i: ("video", p, "IA (Google Veo, Wan 2.2)") for i, p in own.items()}, set()
    for i in sorted(scenes, key=lambda i: -max(scores[i].values(), default=0)):  # the surest scenes choose first
        for c in sorted(pools[i], key=lambda c: -scores[i].get(c["id"], 0)):
            if c["id"] in used:
                continue
            try:
                p = c["path"] if "path" in c else download(c["url"] or nasa_url(c), OUT / f"broll{i}{'.mp4' if c['kind'] == 'video' else '.jpg'}")
            except Exception as e:
                print("b-roll download failed:", c["id"], e)
                continue
            used.add(c["id"])
            out[i] = (c["kind"], p, c["src"])
            print(f"scene {i}: {c['id']} {c['kind']}, match {scores[i].get(c['id'], '?')} | {sc['sentences'][i]}")
            break
    return out


def cover(img, w, h):
    """Scale and centre-crop an image to fill w x h."""
    k = max(w / img.width, h / img.height)
    img = img.convert("RGB").resize((int(img.width * k) + 1, int(img.height * k) + 1))
    return img.crop(((img.width - w) // 2, (img.height - h) // 2, (img.width - w) // 2 + w, (img.height - h) // 2 + h))


def comic(path):
    """Redraws a photo or clip as flat-coloured comic art, moving at 12 drawings per second like hand animation."""
    video = path.suffix == ".mp4"
    out = path.with_name(path.stem + "-comic" + (".mp4" if video else ".png"))
    flt = (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}," + ("fps=12," if video else "") + f"scale={W // 2}:{H // 2},"
           "bilateral=sigmaS=6:sigmaR=0.12,bilateral=sigmaS=6:sigmaR=0.12,split[a][b];"
           "[a]format=yuv444p,lutyuv=y='trunc(val/36)*36+18',eq=saturation=1.5:contrast=1.15,format=gbrp[c];"  # few flat tones
           "[b]format=gray,gblur=1.2,edgedetect=low=0.06:high=0.14,negate,gblur=0.6,format=gbrp[e];"  # ink outlines
           f"[c][e]blend=all_mode=multiply,scale={W}:{H}:flags=lanczos" + (",format=yuv420p" if video else ""))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-filter_complex", flt, "-an",
                    *(["-t", "12", "-c:v", "libx264", "-preset", "veryfast"] if video else ["-frames:v", "1"]), str(out)], check=True)
    return out


def reveal(img, w, h):
    """The real photo, whole and unaltered, framed over a dark blurred copy of itself."""
    bg = cover(img, w, h).filter(ImageFilter.GaussianBlur(40)).point(lambda v: v * 0.45)
    img = ImageOps.contain(img.convert("RGB"), (860, 760))
    img = ImageOps.expand(img, 14, (245, 240, 228))
    bg.paste(img, ((w - img.width) // 2, h // 2 + 20 - img.height // 2))
    return bg


def face_photo(topic):
    """Checked free-licence portrait kept in faces/, named after the person."""
    p = ROOT / "faces" / f"{(hidden_name(topic) or '').lower().replace(' ', '-')}.jpg"
    return p if p.is_file() else None


def clip_frames(path, seconds):
    """Yields W x H RGB frames of a clip, cropped to fill the screen and looped to the scene length."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", path, "-t", f"{seconds:.3f}", "-an",
                          "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    last = None
    try:
        while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
            last = Image.frombytes("RGB", (W, H), b)
            yield last
        while last is not None:  # rounding at the scene end: hold the last frame (a broken clip yields nothing)
            yield last
    finally:  # scene changed: stop this clip's decoder
        p.kill()
        p.wait()


def caption_chunks(sentence, start, end):
    words = sentence.split()
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) == 3 or w[-1] in ",.?!:;":
            chunks.append(" ".join(cur)); cur = []
    if cur:
        chunks.append(" ".join(cur))
    total, t, out = sum(len(c) for c in chunks), start, []
    for c in chunks:
        d = (end - start) * len(c) / total
        out.append((t, t + d, c)); t += d
    return out


def render(s, sc, ep, voice, spans, path):
    dur = len(voice) / SR
    OUT.mkdir(exist_ok=True)
    (OUT / "voice.raw").write_bytes(voice.tobytes())
    m = pcm_from_file(drive_music) if (drive_music := next(OUT.glob("music*.mp3"), None)) else music(dur)
    (OUT / "music.raw").write_bytes(np.resize(m, len(voice)).tobytes())
    starts = [0] + [a for a, _ in spans[1:]] + [dur]
    color = hexrgb(s["color"])
    bgs = [background(s, ep * 10 + i) for i in range(len(spans))]
    clips, sources, stock = [None] * len(spans), set(), [False] * len(spans)
    found = sc["found"] = sc.get("found") or pick_media(sc, range(len(spans) - bool(sc.get("photo"))))  # the last scene is the photo; the English version reuses the same pictures
    for i in range(len(spans)):
        if i in found:
            kind, media, src = found[i]
            try:
                if s.get("look") == "comic" and not src.startswith("IA"):  # AI clips are already drawn (series "ai_style")
                    media = comic(media)
                if kind == "image":
                    bgs[i] = cover(Image.open(media), int(W * 1.1), int(H * 1.1))  # photos get the slow zoom
                else:
                    clips[i] = media
                sources.add(src)
                stock[i] = True
            except Exception as e:  # unreadable image: keep the drawn background
                print("b-roll unreadable:", media, e)
    if photo := sc.get("photo"):
        bgs[-1], clips[-1], stock[-1] = reveal(Image.open(photo), int(W * 1.1), int(H * 1.1)), None, False
        sources.add("Foto: Wikimedia Commons")
    print("b-roll scenes:", sum(stock), "/", len(spans))
    sc["credits"] = sorted(sources)
    dim = Image.new("RGBA", (W, H), (0, 0, 0, 25))  # light touch: the text has its own outline and box
    heads = []
    for i, h in enumerate(sc["headlines"]):
        heads.append(text_img(h.upper(), 104 if i else 120, color if (i == 0 or any(c.isdigit() for c in h)) else (255, 255, 255)))
    head_y = list(sc.get("head_y") or [620] * len(spans))  # flow/script.json can move a headline off a face
    if sc.get("photo"):
        head_y[-1] = 350
    caps = [c for (a, b), x in zip(spans, sc["sentences"]) for c in caption_chunks(x, a, b)]
    cap_cache = {}
    pill = Image.new("RGBA", (W, 200))
    d = ImageDraw.Draw(pill)
    f = font(48)
    label = f"{s['brand']}  #{ep}"  # episode number stays small: cold viewers don't care, fans can still follow
    bw = int(f.getlength(label)) + 60
    d.rounded_rectangle((60, 120, 60 + bw, 200), 40, fill=(10, 10, 25, 200), outline=color, width=5)
    d.text((90, 160), label, font=f, fill=color, anchor="lm")
    shade = Image.new("RGBA", (W, H))
    shade.putalpha(Image.fromarray((np.linspace(0, 90, H)[:, None] * np.ones((1, W))).astype(np.uint8)))

    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", OUT / "voice.raw",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", OUT / "music.raw",
           "-filter_complex", "[2]volume=0.14[m];[1][m]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-15:TP=-1.5[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cur, reader = None, None
    for k in range(int(dur * FPS)):
        t = k / FPS
        i = max(j for j in range(len(spans)) if starts[j] <= t)
        local = (t - starts[i]) / max(0.1, starts[i + 1] - starts[i])
        if i != cur:
            if reader:
                reader.close()
            cur, reader = i, (clip_frames(clips[i], starts[i + 1] - starts[i] + 1) if clips[i] else None)
        if reader and (clip := next(reader, None)):
            frame = clip.convert("RGBA")
            frame.alpha_composite(dim)
        else:  # no clip, or an undecodable one: drawn background
            bg = bgs[i]
            z = 1.0 + 0.08 * local + 0.04 * min(1, max(0, (local - 0.5) / 0.08))  # slow zoom + smooth mid-scene push (a visual change every ~3 s, no jump)
            cw, ch = int(bg.width / z / 1.1), int(bg.height / z / 1.1)
            frame = bg.crop(((bg.width - cw) // 2, (bg.height - ch) // 2, (bg.width + cw) // 2, (bg.height + ch) // 2)).resize((W, H)).convert("RGBA")
            if stock[i]:
                frame.alpha_composite(dim)
        frame.alpha_composite(shade)
        frame.alpha_composite(pill)
        hd = heads[i]
        pop = min(1, (t - starts[i]) / 0.3) if i else 1  # the first frame must already show the headline
        sc_ = 0.85 + 0.15 * (1 + 2.7 * (pop - 1) ** 3 + 1.7 * (pop - 1) ** 2)  # back-out ease
        hd2 = hd.resize((max(1, int(hd.width * sc_)), max(1, int(hd.height * sc_))))
        hd2.putalpha(hd2.getchannel("A").point(lambda v: v * pop))
        frame.alpha_composite(hd2, ((W - hd2.width) // 2, head_y[i] - hd2.height // 2))
        cap = next((c for c in caps if c[0] <= t < c[1]), None)
        if cap:
            if cap[2] not in cap_cache:
                ti = text_img(cap[2].upper(), 76, (255, 255, 255), width=900, stroke=5)
                box = Image.new("RGBA", (ti.width + 20, ti.height))
                ImageDraw.Draw(box).rounded_rectangle((0, 10, box.width, box.height - 10), 30, fill=(10, 10, 25, 170))
                box.alpha_composite(ti, (10, 0))
                cap_cache[cap[2]] = box
            b = cap_cache[cap[2]]
            frame.alpha_composite(b, ((W - b.width) // 2, 1470 - b.height // 2))
        p.stdin.write(frame.convert("RGB").tobytes())
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg failed"


# ---------- Google (YouTube + Drive), OAuth refresh token ----------
def google_token(var="GOOGLE_REFRESH_TOKEN"):
    if not os.environ.get(var):
        return None
    r = requests.post("https://oauth2.googleapis.com/token", data={
        "client_id": os.environ["GOOGLE_CLIENT_ID"], "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
        "refresh_token": os.environ[var], "grant_type": "refresh_token"}, timeout=60)
    if not r.ok:  # Google's body says why (invalid_grant = token revoked or from another client); it holds no secrets
        raise RuntimeError(f"{var} refused by Google: {r.status_code} {r.text}")
    return r.json()["access_token"]


def ok(r):
    if not r.ok:  # Google's body names the reason (e.g. insufficientPermissions); it holds no secrets
        raise RuntimeError(f"{r.status_code} {r.url.split('?')[0]}: {r.text[:500]}")
    return r


def resumable(url, tok, meta, path):
    r = requests.post(url, json=meta, timeout=60, headers={
        "Authorization": f"Bearer {tok}", "X-Upload-Content-Type": "video/mp4",
        "X-Upload-Content-Length": str(path.stat().st_size)})
    ok(r)
    with open(path, "rb") as f:
        r = requests.put(r.headers["Location"], data=f, headers={"Content-Type": "video/mp4"}, timeout=1800)
    return ok(r).json()


def next_slot(now, hour=9, tz="Europe/Lisbon"):
    """Next fixed publishing time. GitHub starts scheduled runs hours late, so YouTube does the timing."""
    t = (now + datetime.timedelta(minutes=30)).astimezone(zoneinfo.ZoneInfo(tz))
    slot = t.replace(hour=hour, minute=0, second=0, microsecond=0)
    if slot < t:
        slot += datetime.timedelta(days=1)
    return slot.astimezone(datetime.UTC)


def script_patience(now, slot):
    """(seconds to wait for a good model, whether plan B is allowed afterwards)."""
    if not slot:
        return 1200, True  # manual run: someone is waiting
    wait = min((slot - now).total_seconds() - 45 * 60, 255 * 60)
    return max(wait, 1200), (slot - now).total_seconds() - wait < 3 * 3600


def youtube_upload(tok, s, sc, ep, path, publish_at=None):
    tags = (s["hashtags"] + ["#" + t.replace(" ", "") for t in sc["tags"][:2]])[:5]
    desc = f"{sc['description']}\n\n{s['description_footer'].replace('{next}', str(ep + 1))}\n\n{' '.join(tags)}"
    if sc.get("credits"):
        desc += ("\nImages: " if s["language"].startswith("en") else "\nImagens: ") + ", ".join(sc["credits"])
    v = resumable("https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status", tok, {
        "snippet": {"title": sc["title"], "description": desc, "tags": sc["tags"], "categoryId": "27",
                    "defaultLanguage": s["language"], "defaultAudioLanguage": s["language"]},
        "status": {**({"privacyStatus": "private", "publishAt": publish_at.strftime("%Y-%m-%dT%H:%M:%SZ")} if publish_at
                      else {"privacyStatus": "public"}), "selfDeclaredMadeForKids": False,
                   "containsSyntheticMedia": s.get("ai_disclosure", False) or any(c.startswith(("IA", "AI")) for c in sc.get("credits", []))}}, path)
    # Unaudited API projects get forced to private by YouTube; record what we actually got.
    return v["id"], v["status"]["privacyStatus"]


def drive_upload(tok, path, plan):
    # drive.file can only write into folders this app created, so the app makes its own and remembers it
    if not plan.get("drive_folder"):
        r = requests.post("https://www.googleapis.com/drive/v3/files", headers={"Authorization": f"Bearer {tok}"}, timeout=60,
                          json={"name": "youtube-agent videos", "mimeType": "application/vnd.google-apps.folder"})
        ok(r)
        plan["drive_folder"] = r.json()["id"]
    meta = {"name": path.name, "parents": [plan["drive_folder"]]}
    return resumable("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable", tok, meta, path)["id"]


def drive_inbox(tok, plan):
    """Downloads from the Drive inbox folder: .txt = topic ideas (go to the front of the queue), .mp3 = background music."""
    folder = os.environ.get("DRIVE_INBOX_ID")
    if not folder:
        return
    h = {"Authorization": f"Bearer {tok}"}
    files = requests.get("https://www.googleapis.com/drive/v3/files", headers=h, timeout=60, params={
        "q": f"'{folder}' in parents and trashed=false", "fields": "files(id,name)"}).json().get("files", [])
    seen = plan.setdefault("drive_seen", [])
    for f in files:
        get = lambda: requests.get(f"https://www.googleapis.com/drive/v3/files/{f['id']}?alt=media", headers=h, timeout=300)
        if f["name"].lower().endswith(".mp3"):
            (OUT / f"music-{f['id']}.mp3").write_bytes(get().content)
        elif f["name"].lower().endswith(".txt") and f["id"] not in seen:
            plan.setdefault("inbox_ideas", []).extend(l.strip() for l in get().text.splitlines() if l.strip())
            seen.append(f["id"])


def refresh_stats(tok, log):
    ids = [e["youtube_id"] for e in log if e.get("youtube_id")][-50:]
    if not ids:
        return
    h = {"Authorization": f"Bearer {tok}"}
    for v in requests.get("https://www.googleapis.com/youtube/v3/videos", headers=h, timeout=60, params={
            "part": "statistics,status", "id": ",".join(ids)}).json().get("items", []):
        e = next(e for e in log if e.get("youtube_id") == v["id"])
        e["stats"] = {k: int(x) for k, x in v["statistics"].items() if x.isdigit()}
        e["privacy"] = v["status"]["privacyStatus"]
        e["ai_label"] = v["status"].get("containsSyntheticMedia", False)
        e["upload_status"] = v["status"].get("rejectionReason") or v["status"].get("uploadStatus")
    try:  # retention = best signal for hook quality; optional
        r = requests.get("https://youtubeanalytics.googleapis.com/v2/reports", headers=h, timeout=60, params={
            "ids": "channel==MINE", "startDate": "2020-01-01", "endDate": datetime.date.today().isoformat(),
            "metrics": "averageViewPercentage,averageViewDuration,subscribersGained", "dimensions": "video",
            "filters": "video==" + ",".join(ids)}).json()
        for vid, pct, avd, subs in r.get("rows", []):
            next(e for e in log if e.get("youtube_id") == vid)["stats"].update(avg_view_pct=pct, avg_view_s=avd, subs=subs)
        for e in log[-8:]:  # where views come from: a collapse of SHORTS means YouTube stopped pushing the video
            if e.get("youtube_id"):
                r = requests.get("https://youtubeanalytics.googleapis.com/v2/reports", headers=h, timeout=60, params={
                    "ids": "channel==MINE", "startDate": "2020-01-01", "endDate": datetime.date.today().isoformat(),
                    "metrics": "views", "dimensions": "insightTrafficSourceType", "filters": "video==" + e["youtube_id"]}).json()
                e["stats"]["sources"] = dict(r.get("rows", []))
                print("ep", e["ep"], e.get("ai_label"), e["stats"].get("viewCount"), e["stats"]["sources"], r.get("error", ""))
    except Exception as e:
        print("analytics skipped:", e)


def translate(s, sc, topic):
    """The same episode in English: same story, same scenes, one line for one line."""
    if sc.get("en"):
        return sc["en"]
    name, n = hidden_name(topic), len(sc["sentences"])
    prompt = f"""Rewrite this European Portuguese YouTube Short in natural spoken American English for a native audience. Same story, same facts, same order: sentence by sentence, because every sentence has its own picture. Add no facts, names or numbers.
Sentences: short, easy to follow when heard once, numbers and units in words, at most {MAX_CHARS} characters in total. Sentence 1 must hook in 2 seconds.
Headlines: 2-4 words each, one per sentence. Title: {s['en']['title_rule']}
{f'The name {name} is the surprise: it must be in the last sentence and be the last headline, and appear NOWHERE before, nor in the title or description.' if name else ''}
Script: {json.dumps({k: sc[k] for k in ('topic', 'title', 'description', 'tags', 'sentences', 'headlines')}, ensure_ascii=False)}
Answer only JSON with the same keys and the same number of sentences and headlines ({n}), all in English."""
    for _ in range(3):
        en = llm_json(prompt, 1200)
        try:
            assert all(isinstance(en[k], str) and en[k] for k in ("topic", "title", "description")) and isinstance(en["tags"], list), "missing keys"
            assert all(len(en[k]) == n and all(isinstance(x, str) and x for x in en[k]) for k in ("sentences", "headlines")), "list lengths"
            assert sum(map(len, en["sentences"])) <= MAX_CHARS + 60 and not unspeakable(en["sentences"]), "too long or digits in the spoken text"
            assert not name or (name in en["sentences"][-1] and not name_leaks(en, topic)), "the name is not (only) at the end"
            return {k: en[k] for k in ("topic", "title", "description", "tags", "sentences", "headlines")} | {"title": en["title"][:100]}
        except (AssertionError, KeyError, TypeError) as e:
            print("English script rejected:", e)
            prompt += f"\nYour last answer was rejected: {e}."
    raise RuntimeError("no usable English script")


def channel_id(tok):
    r = requests.get("https://www.googleapis.com/youtube/v3/channels", params={"part": "id", "mine": "true"},
                     headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    return ok(r).json()["items"][0]["id"]


def english_slot(day, now):
    """Same day as the Portuguese video, at 18:00 Lisbon (early afternoon in the US). None = publish now."""
    t = day.astimezone(zoneinfo.ZoneInfo("Europe/Lisbon")).replace(hour=18, minute=0, second=0, microsecond=0)
    return t.astimezone(datetime.UTC) if t > now + datetime.timedelta(minutes=5) else None


def english_version(s, sc, topic, log, day):
    """Voices, renders and uploads the episode to the English channel. Returns its log entry (None on a test run)."""
    x = {**sc, **translate(s, sc, topic)}
    print("English script:", json.dumps({k: x[k] for k in ("title", "sentences", "headlines")}, ensure_ascii=False))
    s = {**s, **s["en"]}
    ep = 1 + sum(e["series"] == s["id"] and bool(e.get("en")) for e in log)
    voice, spans, engine = build_voice(s, x["sentences"])
    path = OUT / f"{s['id']}-en-ep{ep}.mp4"
    render(s, x, ep, voice, spans, path)
    x["credits"] = [c.replace("IA (", "AI (").replace("Foto:", "Photo:") for c in x["credits"]]
    print("rendered", path, f"{len(voice) / SR:.1f}s")
    tok = google_token("GOOGLE_REFRESH_TOKEN_EN")
    if not tok or os.environ.get("DRY_RUN") == "true":
        return None
    if channel_id(tok) == channel_id(google_token()):  # the wrong channel was picked on Google's consent page
        raise RuntimeError("GOOGLE_REFRESH_TOKEN_EN belongs to the Portuguese channel: authorise it again and pick the English one")
    now = datetime.datetime.now(datetime.UTC)
    slot = english_slot(day, now)
    vid, privacy = youtube_upload(tok, s, x, ep, path, slot)
    return {"ep": ep, "title": x["title"], "tts": engine, "seconds": round(len(voice) / SR, 1), "publish_at": (slot or now).isoformat(timespec="minutes"),
            "youtube_id": vid, "privacy": privacy, "url": f"https://youtube.com/shorts/{vid}"}


def pick_series(plan, log):
    """Shares episodes by weight, always the series furthest behind. A curated series (checked facts only) rests when its queue is empty."""
    ready = [s for s in plan["series"] if s.get("active") and not (s.get("curated") and not plan["queue"].get(s["id"]))]
    if want := os.environ.get("SERIES"):
        return next(s for s in ready if s["id"] == want)
    count = lambda s: sum(e["series"] == s["id"] and e["date"] >= plan["hooks_since"] for e in log)
    return min(ready, key=lambda s: (count(s) + 1) / s["weight"])


def pick_hook(plan, log, now=None):
    """Tries every opening style 4 times, then keeps the one with the best median views (videos 2+ days live)."""
    # shortcut: 4 videos per hook is a rough signal (views swing 10x between videos); raise it once the channel is steadier.
    now = now or datetime.datetime.now(datetime.UTC)
    seen = {h: [e for e in log if e.get("hook_experiment") == h and e["date"] >= plan["hooks_since"]] for h in plan["hooks"]}
    least = min(plan["hooks"], key=lambda h: len(seen[h]))
    if len(seen[least]) < 4:
        return least
    old = lambda e: now - datetime.datetime.fromisoformat(e.get("publish_at", e["date"])) > datetime.timedelta(days=2)
    med = {h: statistics.median([e["stats"].get("viewCount", 0) for e in es if old(e) and e.get("stats")] or [0]) for h, es in seen.items()}
    print("hook medians:", med)
    return max(med, key=med.get)


def refill_queue(s, plan, log):
    """The user's Drive ideas go first; when topics run low the LLM proposes more, steered by what got views."""
    queue = plan["queue"].setdefault(s["id"], [])
    if s.get("curated"):  # real people and events: topics carry facts checked by hand, never invented by the LLM
        return
    ideas = plan.pop("inbox_ideas", [])
    queue[:0] = [x for x in ideas if x not in queue]
    if len(queue) >= 3:
        return
    done = sorted((e for e in log if e["series"] == s["id"]), key=lambda e: -e.get("stats", {}).get("viewCount", 0))
    try:
        new = llm_json(f"""Propõe 6 temas novos para uma série de YouTube Shorts em português europeu.
Regras da série: {s['style']}
Vídeos já feitos, com as visualizações (do melhor para o pior):
{chr(10).join(f"{e.get('stats', {}).get('viewCount', 0)}: {e['topic']}" for e in done)}
Quatro temas próximos dos que tiveram mais visualizações e dois diferentes, para experimentar. Nada repetido nem parecido com os já feitos ou com estes em fila: {queue}
Cada tema tem de ter consequências reais, visuais e com números bem estabelecidos.
Responde só JSON: {{"topics": ["E se ...?", ...]}}""")["topics"]
        queue += [x for x in new if isinstance(x, str) and x and x not in queue][:6]
        print("new topics:", queue)
    except Exception as e:  # an empty queue is fine: write_script then picks its own topic
        print("topic refill skipped:", e)


def too_soon(last, now=None):
    now = now or datetime.datetime.now(datetime.UTC)
    return now - datetime.datetime.fromisoformat(last) < datetime.timedelta(hours=20)


# ---------- main ----------
def main():
    started = time.time()
    plan = json.loads((ROOT / "plan.json").read_text())
    log_path = ROOT / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    OUT.mkdir(exist_ok=True)
    tok = google_token()
    if tok:  # also on skip days, so the weekly review sees fresh numbers
        refresh_stats(tok, log)
        try:  # the English channel never holds up the Portuguese one
            if en_tok := google_token("GOOGLE_REFRESH_TOKEN_EN"):
                refresh_stats(en_tok, [e["en"] for e in log if e.get("en")])
        except Exception as e:
            print("English stats skipped:", e)
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    if os.environ.get("STATS_ONLY") == "true":
        return
    if os.environ.get("ENGLISH_ONLY") == "true":  # the episode in flow/ went out in Portuguese only
        topic = json.loads((ROOT / "flow" / "script.json").read_text())["for_topic"]
        sc = flow_episode(topic) | {"photo": face_photo(topic)}
        entry = next(e for e in reversed(log) if e["title"] == sc["title"])
        if entry.get("en"):
            print("Already on the English channel:", entry["en"]["url"])
            return
        s = next(s for s in plan["series"] if s["id"] == entry["series"])
        if en := english_version(s, sc, topic, log, datetime.datetime.fromisoformat(entry["publish_at"])):
            entry["en"] = en
            log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
            print(json.dumps(en, ensure_ascii=False))
        return
    # scheduled runs go live at the fixed hour; a manual run publishes right away
    now = datetime.datetime.now(datetime.UTC)
    slot = next_slot(now) if os.environ.get("GITHUB_EVENT_NAME") == "schedule" else None
    if slot and log and too_soon(log[-1].get("publish_at", log[-1]["date"]), slot):
        print("Last video", log[-1]["date"], "already covers the next 09:00 slot: one video a day, nothing to do.")
        return
    try:  # Google refuses YouTube and Drive scopes in one consent, so 2 tokens; Drive is optional, never blocks a video
        drive_tok = google_token("GOOGLE_DRIVE_TOKEN")
    except RuntimeError as e:
        print("Drive skipped:", e)
        drive_tok = None
    if drive_tok:
        drive_inbox(drive_tok, plan)
    s = pick_series(plan, log)
    ep = s["first_episode"] + sum(e["series"] == s["id"] for e in log)
    plan["hook_experiment"] = pick_hook(plan | {"hooks": s.get("hooks", plan["hooks"])}, log)
    refill_queue(s, plan, log)
    queue = plan["queue"][s["id"]]
    topic = queue[0] if queue else None
    # at night there is time to wait (the free quota resets around 08:00 Lisbon); plan B only when no later run can make the slot
    wait, last = script_patience(now, slot)
    try:
        sc = flow_episode(topic) or write_script(s, topic, ep, [e["title"] for e in log if e["series"] == s["id"]], plan["hook_experiment"], wait, last)
    except RuntimeError as e:
        if last:
            raise
        print("Leaving this episode to the next scheduled run:", e)
        return
    print("script:", json.dumps({k: sc.get(k) for k in ("title", "sentences", "headlines", "broll")}, ensure_ascii=False))
    sc["photo"] = face_photo(topic)
    english = bool(s.get("en")) and bool(os.environ.get("GOOGLE_REFRESH_TOKEN_EN") or os.environ.get("DRY_RUN") == "true")
    if english:
        try:  # now, while the good models answer; tried again at the end if this fails
            sc["en"] = translate(s, sc, topic)
        except Exception as e:
            print("English script failed, trying again later:", e)
    ready = len(sc.get("own_clips") or {}) + bool(sc["photo"]) >= len(sc["sentences"])  # every scene already has its picture
    job = None if ready else ai_clips_start(sc, s.get("ai_style", "cinematic"))  # the GPU job runs on Kaggle while the voice is made here
    voice, spans, engine = build_voice(s, sc["sentences"])
    until = started + 290 * 60  # leaves an hour of the run's 355 min for matching, rendering and upload
    sc["ai_media"] = ai_clips_wait(job, until)
    # Kaggle sometimes hangs on a bad machine: try once more if the 355 min limit of the run allows it
    if job and not any(sc["ai_media"]) and time.time() - started < 200 * 60:
        print("No AI clips, asking Kaggle once more")
        sc["ai_media"] = ai_clips_wait(ai_clips_start(sc, s.get("ai_style", "cinematic")), until)
    path = OUT / f"{s['id']}-ep{ep}.mp4"
    render(s, sc, ep, voice, spans, path)
    print("rendered", path, f"{len(voice) / SR:.1f}s")
    if not tok or os.environ.get("DRY_RUN") == "true":
        if english:
            english_version(s, sc, topic, log, now)
        print("Test run: nothing uploaded or logged.")
        return
    now = datetime.datetime.now(datetime.UTC)
    if slot and slot < now + datetime.timedelta(minutes=5):  # the wait ran past the slot: publish now
        slot = None
    tok = google_token()  # Google tokens last 1 h; waiting for Gemini and the AI clips takes longer
    vid, privacy = youtube_upload(tok, s, sc, ep, path, slot)
    entry = {"date": now.isoformat(timespec="minutes"), "publish_at": (slot or now).isoformat(timespec="minutes"), "series": s["id"], "ep": ep,
             "language": s["language"], "title": sc["title"], "topic": sc["topic"], "hook": sc["sentences"][0],
             "hook_experiment": plan.get("hook_experiment", ""), "tts": engine, "seconds": round(len(voice) / SR, 1),
             "youtube_id": vid, "privacy": privacy, "url": f"https://youtube.com/shorts/{vid}"}
    try:
        entry["drive_id"] = drive_upload(google_token("GOOGLE_DRIVE_TOKEN"), path, plan) if drive_tok else None
    except Exception as e:  # the video is already on YouTube; don't lose the log entry over the archive copy
        print("Drive archive failed:", e)
    if topic:
        queue.remove(topic)
    log.append(entry)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    (ROOT / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(json.dumps(entry, ensure_ascii=False))
    if english and time.time() - started < 325 * 60:  # everything Portuguese is saved by now
        try:
            if en := english_version(s, sc, topic, log, slot or now):
                entry["en"] = en
                log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
                print(json.dumps(en, ensure_ascii=False))
        except Exception as e:
            print("ENGLISH VERSION FAILED, the Portuguese one is out:", e)


if __name__ == "__main__":
    main()
