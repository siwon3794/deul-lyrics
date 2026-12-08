"""DEUL AI 가사 정렬 작업기.

노래에서 목소리만 분리(Demucs)한 뒤, 이미 알고 있는 가사를 목소리에 맞춰
글자 단위로 정렬(Meta MMS forced alignment)해서 줄마다 시작 시각을 저장해요.
GitHub Actions 무료 CPU 에서 돌아가고, 비밀값은 필요 없어요
(쓸 수 있는 건 "곡 주인이 직접 맞춘 싱크가 없는 곡의 가사 시각"뿐).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
ANON = os.environ["SUPABASE_ANON"]
SITE = os.environ.get("SITE_URL", "https://deulmusic.com").rstrip("/")


def r2_base():
    v = os.environ.get("R2_PUBLIC_URL", "").rstrip("/")
    if v:
        return v
    try:
        with urllib.request.urlopen(f"{SITE}/api/r2-base", timeout=30) as r:
            return (json.loads(r.read().decode()).get("base") or "").rstrip("/")
    except Exception as e:
        print("r2-base failed", e)
        return ""


R2 = r2_base()
LIMIT = int(os.environ.get("ALIGN_LIMIT", "4"))
BUDGET = float(os.environ.get("ALIGN_BUDGET_SEC", "2100"))


def rpc(name, payload):
    req = urllib.request.Request(
        f"{SUPABASE_URL}/rest/v1/rpc/{name}",
        data=json.dumps(payload).encode(),
        headers={"apikey": ANON, "Authorization": f"Bearer {ANON}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode()
        return json.loads(body) if body else None


def log(track, status, msg, secs=None):
    try:
        rpc("log_align_job", {"p_track": track, "p_status": status, "p_message": msg[:2000], "p_seconds": secs})
    except Exception as e:  # 기록 실패는 무시
        print("log failed", e)


def lyric_lines(text):
    """웹(lib/lyricsync.ts lyricLines)과 똑같은 기준으로 줄을 나눠요."""
    out = []
    for l in (text or "").split("\n"):
        l = l.strip()
        if not l or re.fullmatch(r"\[.*\]", l) or re.fullmatch(r"\(.*\)", l):
            continue
        out.append(l)
    return out


def audio_url(t):
    if t.get("storage") == "r2" and R2:
        return f"{R2}/{t['audio_path']}"
    return f"{SUPABASE_URL}/storage/v1/object/public/tracks/{t['audio_path']}"


_models = {}


def models():
    if "bundle" not in _models:
        import torchaudio
        import uroman as ur

        bundle = torchaudio.pipelines.MMS_FA
        _models["bundle"] = bundle
        _models["model"] = bundle.get_model(with_star=False).eval()
        _models["tokenizer"] = bundle.get_tokenizer()
        _models["aligner"] = bundle.get_aligner()
        _models["uroman"] = ur.Uroman()
    return _models


def romanize(word):
    r = models()["uroman"].romanize_string(word).lower()
    return re.sub(r"[^a-z']", "", r)


def fill_and_order(starts):
    known = [i for i, v in enumerate(starts) if v is not None]
    for i in range(len(starts)):
        if starts[i] is None:
            prev = max([k for k in known if k < i], default=None)
            nxt = min([k for k in known if k > i], default=None)
            if prev is not None and nxt is not None:
                starts[i] = round(starts[prev] + (starts[nxt] - starts[prev]) * (i - prev) / (nxt - prev), 2)
            elif prev is not None:
                starts[i] = round(starts[prev] + 2.5 * (i - prev), 2)
            elif nxt is not None:
                starts[i] = max(0.0, round(starts[nxt] - 2.5 * (nxt - i), 2))
            else:
                starts[i] = 0.0
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1]:
            starts[i] = starts[i - 1]
    return starts


HANGUL = re.compile(r"[0-9a-zA-Z\uac00-\ud7a3]")


def whisper_words(vocals):
    """목소리 트랙을 Whisper 로 받아 적어요: [(단어, 시작, 끝), ...]"""
    from faster_whisper import WhisperModel

    if "whisper" not in _models:
        _models["whisper"] = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cpu", compute_type="int8")
    segs, _ = _models["whisper"].transcribe(
        vocals, language="ko", word_timestamps=True, vad_filter=True,
        condition_on_previous_text=False, beam_size=5,
    )
    out = []
    for sg in segs:
        for w in sg.words or []:
            out.append((w.word, float(w.start), float(w.end)))
    return out


def ordered_match(a, b):
    """두 글자열을 앞에서부터 순서대로 맞춰요 (편집 거리). 같은 글자끼리 짝지은 (i, j) 목록."""
    import numpy as np

    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    bj = np.array([ord(c) for c in b])
    for i in range(1, n + 1):
        eq = (bj != ord(a[i - 1])).astype(np.int32)
        row = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + eq)
        # 가로(받아쓰기에만 있는 글자) 이동은 누적 최소로
        cur = np.empty(m + 1, dtype=np.int32)
        cur[0] = i
        prev = i
        for j in range(1, m + 1):
            v = row[j - 1]
            if prev + 1 < v:
                v = prev + 1
            cur[j] = v
            prev = v
        D[i] = cur
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and D[i, j] == D[i - 1, j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    # 홀로 떨어진 한 글자 짝은 우연일 수 있어 버려요
    keep = []
    for k, (x, y) in enumerate(pairs):
        near = any(abs(x - x2) == 1 and abs(y - y2) == 1 for x2, y2 in pairs[max(0, k - 1) : k + 2] if (x2, y2) != (x, y))
        if near:
            keep.append((x, y))
    return keep


def match_whisper(lines, words):
    """받아 적은 글자와 가사 글자를 맞춰서, 줄마다 시작 시각을 찾아요 (못 찾으면 None)."""
    tr, tt = [], []
    for w, a, b in words:
        cs = HANGUL.findall(w)
        for k, c in enumerate(cs):
            tr.append(c)
            tt.append(a + (b - a) * k / max(1, len(cs)))
    ly, owner, pos = [], [], []
    for i, l in enumerate(lines):
        cs = HANGUL.findall(l)
        for k, c in enumerate(cs):
            ly.append(c)
            owner.append(i)
            pos.append(k)
    hit = {j: tt[k] for j, k in ordered_match(ly, tr)}
    starts = [None] * len(lines)
    total = [0] * len(lines)
    got = [0] * len(lines)
    first = [None] * len(lines)
    for j, li in enumerate(owner):
        total[li] += 1
        if j in hit:
            got[li] += 1
            if first[li] is None:
                first[li] = (pos[j], hit[j])
    for i in range(len(lines)):
        if total[i] and got[i] / total[i] >= 0.34 and first[i] and first[i][0] <= max(2, total[i] * 0.4):
            k, t = first[i]
            starts[i] = round(max(0.0, t - 0.22 * k), 2)
    return starts, tr


def mms_starts(lines, wav, target):
    import torch

    m = models()
    words, owner = [], []
    for i, l in enumerate(lines):
        for w in l.split():
            r = romanize(w)
            if r:
                words.append(r)
                owner.append(i)
    if not words:
        return [None] * len(lines)
    chunk = target * 30
    ems = []
    with torch.inference_mode():
        for s in range(0, wav.size(1), chunk):
            seg = wav[:, s : s + chunk]
            if seg.size(1) < target // 2:
                continue
            e, _ = m["model"](seg)
            ems.append(e)
    emission = torch.cat(ems, dim=1)
    spans = m["aligner"](emission[0], m["tokenizer"](words))
    spf = wav.size(1) / emission.size(1) / target
    starts = [None] * len(lines)
    for wi, sp in enumerate(spans):
        li = owner[wi]
        if starts[li] is None and sp:
            starts[li] = round(sp[0].start * spf, 2)
    return starts


def align(t, workdir):
    import torchaudio

    lines = lyric_lines(t["lyrics"])
    if not lines:
        return None, "가사 줄 없음"
    src = os.path.join(workdir, "song.mp3")
    req = urllib.request.Request(audio_url(t), headers={"User-Agent": "Mozilla/5.0 (DEUL lyric aligner)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(src, "wb") as f:
        f.write(r.read())
    subprocess.run(
        [sys.executable, "-m", "demucs.separate", "-n", "htdemucs", "--two-stems=vocals", "-o", workdir, src],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    vocals = os.path.join(workdir, "htdemucs", "song", "vocals.wav")

    # 1) Whisper: 실제로 부른 말을 받아 적고 가사와 맞춰요 (반복·생략에 강해요)
    ws = whisper_words(vocals)
    w_starts, heard = match_whisper(lines, ws)

    # 2) MMS: 가사 글자를 목소리에 바로 맞춰요 (Whisper 가 못 들은 줄 보충)
    wav, sr = torchaudio.load(vocals)
    wav = wav.mean(0, keepdim=True)
    target = models()["bundle"].sample_rate
    if sr != target:
        wav = torchaudio.functional.resample(wav, sr, target)
    try:
        m_starts = mms_starts(lines, wav, target)
    except Exception as e:
        print("mms failed", e)
        m_starts = [None] * len(lines)

    # 3) 합치기: Whisper 우선, 비는 줄은 앞뒤 Whisper 시각 사이에 들어오는 MMS 값, 그래도 없으면 보간
    final = list(w_starts)
    for i, v in enumerate(final):
        if v is not None or m_starts[i] is None:
            continue
        lo = max([final[k] for k in range(i) if final[k] is not None], default=0.0)
        hi = min([w_starts[k] for k in range(i + 1, len(lines)) if w_starts[k] is not None], default=1e9)
        if lo <= m_starts[i] <= hi:
            final[i] = m_starts[i]
    diffs = sorted(abs(a - b) for a, b in zip(w_starts, m_starts) if a is not None and b is not None)
    med = diffs[len(diffs) // 2] if diffs else -1
    wn = sum(v is not None for v in w_starts)
    note = (
        f"{len(lines)}줄 · Whisper 일치 {wn}줄 · MMS와 차이 중앙값 {med:.2f}s\n"
        f"W={w_starts}\nM={m_starts}\nheard={''.join(heard)[:600]}"
    )
    return {"n": len(lines), "t": fill_and_order(final)}, note


def main():
    pending = rpc("align_pending_count", {})
    print("pending:", pending)
    if not pending:
        return
    began = time.time()
    tracks = rpc("tracks_to_align", {"p_limit": LIMIT}) or []
    for t in tracks:
        if time.time() - began > BUDGET:
            break
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory() as d:
                sync, note = align(t, d)
            secs = round(time.time() - t0, 1)
            if sync:
                ok = rpc("save_aligned_lyrics", {"p_track": t["id"], "p_sync": sync})
                log(t["id"], "done" if ok else "skipped", note, secs)
                print("done", t["id"], note, secs)
            else:
                log(t["id"], "skipped", note, secs)
        except subprocess.CalledProcessError as e:
            log(t["id"], "error", "demucs: " + (e.stderr or b"").decode(errors="ignore")[-1500:], round(time.time() - t0, 1))
        except Exception:
            log(t["id"], "error", traceback.format_exc()[-1800:], round(time.time() - t0, 1))
            traceback.print_exc()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(None, "error", "main: " + traceback.format_exc()[-1800:])
        raise
