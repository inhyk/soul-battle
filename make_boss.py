# -*- coding: utf-8 -*-
"""
보스전 스타일 오리지널 배틀 테마 생성기
- 질주하는 16분음표 베이스 + 파워코드 스탭 + 드라마틱 리드 + 강렬한 드럼
- 긴장 고조 -> 메인 테마 -> 브레이크다운 -> 클라이맥스 구성
"""
import numpy as np
import wave

SR = 44100
BPM = 160
BEAT = 60.0 / BPM
u = BEAT / 4.0          # 16분음표 한 칸

NOTE_BASE = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
             'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}


def freq(note):
    if note is None:
        return 0.0
    name, octv = note[:-1], int(note[-1])
    n = NOTE_BASE[name] + (octv - 4) * 12 - 9
    return 440.0 * (2 ** (n / 12.0))


# ---------------------------------------------------------------------------
# 파형
# ---------------------------------------------------------------------------
def saw(t, f):
    return 2.0 * (t * f - np.floor(0.5 + t * f)) if f else np.zeros_like(t)


def square(t, f, duty=0.5):
    if not f:
        return np.zeros_like(t)
    return np.where((t * f) % 1.0 < duty, 1.0, -1.0)


def adsr(n, a=0.004, d=0.03, s=0.7, r=0.02):
    env = np.ones(n)
    ai = min(int(a * SR), n)
    di = min(int(d * SR), max(0, n - ai))
    ri = min(int(r * SR), n)
    if ai > 0:
        env[:ai] = np.linspace(0, 1, ai)
    if di > 0:
        env[ai:ai + di] = np.linspace(1, s, di)
    env[ai + di:] = s
    if ri > 0:
        env[-ri:] = np.linspace(env[-ri], 0, ri)
    return env


def tone(note, dur, wave_fn, amp=0.3, detune=0.0, **kw):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq(note)
    if not f:
        return np.zeros(n)
    sig = wave_fn(t, f)
    if detune:
        sig = 0.5 * sig + 0.5 * wave_fn(t, f * (2 ** (detune / 1200.0)))
    return sig * adsr(n, **kw) * amp


def power_chord(root, dur, amp=0.3):
    """루트 + 5도 + 옥타브 파워코드 (saw, 살짝 디튠)."""
    name, octv = root[:-1], int(root[-1])
    r = NOTE_BASE[name]
    fifth_idx = (r + 7)
    fifth = list(NOTE_BASE.keys())[fifth_idx % 12] + str(octv + fifth_idx // 12)
    oct_up = name + str(octv + 1)
    n = int(dur * SR)
    buf = np.zeros(n)
    for nt in (root, fifth, oct_up):
        s = tone(nt, dur, saw, amp=amp * 0.6, detune=10,
                 a=0.003, d=0.04, s=0.75, r=0.03)
        buf[:len(s)] += s[:n]
    return buf


# ---------------------------------------------------------------------------
# 드럼
# ---------------------------------------------------------------------------
def kick(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 140 * np.exp(-t * 32) + 48
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 16) * 1.0


def snare(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    noise = np.random.uniform(-1, 1, n)
    body = np.sin(2 * np.pi * 190 * t) * 0.5
    return (noise * 0.75 + body) * np.exp(-t * 26) * 0.7


def hat(dur, decay=90):
    n = int(dur * SR); t = np.arange(n) / SR
    return np.random.uniform(-1, 1, n) * np.exp(-t * decay) * 0.3


def crash(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    return np.random.uniform(-1, 1, n) * np.exp(-t * 6) * 0.4


def _add(buf, sig, pos):
    end = min(pos + len(sig), len(buf))
    buf[pos:end] += sig[:end - pos]


# ---------------------------------------------------------------------------
# 곡 재료 (D단조 계열 배틀 진행)
# ---------------------------------------------------------------------------
# 베이스 근음 진행: Dm - Bb - F - C - Dm - Bb - C - A(도미넌트, 긴장)
bass_prog = ['D2', 'A#1', 'F1', 'C2', 'D2', 'A#1', 'C2', 'A1']

# 리드 멜로디: (음, 16분음표 칸수). D 하모닉 마이너의 극적인 선율
lead = [
    ('D5', 2), ('F5', 2), ('A5', 3), ('G5', 1), ('F5', 2), ('E5', 2),
    ('D5', 2), ('A5', 2), ('D6', 4),
    ('C6', 2), ('A#5', 2), ('A5', 3), ('G5', 1), ('F5', 2), ('E5', 2),
    ('F5', 2), ('E5', 2), ('D5', 4), (None, 2),
    ('A5', 2), ('C#6', 2), ('D6', 3), ('C#6', 1), ('D6', 2), ('E6', 2),
    ('F6', 3), ('E6', 1), ('D6', 2), ('C#6', 2), ('D6', 4),
    ('A#5', 2), ('A5', 2), ('G5', 2), ('F5', 2), ('E5', 2), ('D5', 2),
    ('C#5', 2), ('E5', 2), ('D5', 4),
]


def build_bass():
    """마디당 근음 하나를 16분음표 16번 질주. 8마디 = 1사이클."""
    out = []
    for root in bass_prog:
        for i in range(16):
            # 매 4번째 칸은 옥타브 위로 튀어 그루브
            note = root if i % 4 != 2 else root[:-1] + str(int(root[-1]) + 1)
            out.append(tone(note, u, saw, amp=0.36, detune=8,
                            a=0.002, d=0.015, s=0.5, r=0.02))
    return np.concatenate(out)


def build_chords():
    """마디당 파워코드를 8분음표 스탭으로 리듬감 있게."""
    out = []
    pattern = [1, 0, 1, 1, 0, 1, 0, 1]  # 8분음표 8칸 중 스탭 위치
    for root in bass_prog:
        rname = root[:-1] + str(int(root[-1]) + 1)  # 한 옥타브 위 코드
        for hit in pattern:
            seg = power_chord(rname, u * 2, amp=0.22) if hit \
                else np.zeros(int(u * 2 * SR))
            out.append(seg)
    return np.concatenate(out)


def build_lead():
    out = []
    for note, ticks in lead:
        dur = u * ticks
        if note is None:
            out.append(np.zeros(int(dur * SR)))
        else:
            out.append(tone(note, dur, lambda t, f: square(t, f, 0.5),
                            amp=0.24, detune=6,
                            a=0.003, d=0.05, s=0.65, r=0.04))
    return np.concatenate(out)


def build_drums(total_len, intensity=1.0):
    out = np.zeros(total_len)
    n_steps = int(total_len / (u * SR))
    for i in range(n_steps):
        pos = int(i * u * SR)
        b16 = i % 16
        if b16 % 4 == 0:                    # 킥: 정박
            _add(out, kick(u * 2) * intensity, pos)
        if b16 in (4, 12):                  # 스네어: 백비트
            _add(out, snare(u * 2) * intensity, pos)
        if b16 == 14 and intensity > 0.9:   # 필인 느낌
            _add(out, snare(u) * 0.8, pos)
        _add(out, hat(u) * intensity, pos)  # 하이햇: 16분
    return out


def fit(track, L):
    if len(track) < L:
        return np.concatenate([track, np.zeros(L - len(track))])
    return track[:L]


def main():
    np.random.seed(3)
    bass = build_bass()
    chords = build_chords()
    lead = build_lead()
    L = len(bass)
    chords, lead = fit(chords, L), fit(lead, L)

    # 각 섹션 조합
    intro = bass * 0.55 + chords * 0.5                     # 긴장 도입(리드X, 여림)
    verse = bass + chords                                  # 리드 전 그루브
    main_theme = bass + chords + lead                      # 메인 배틀 테마
    breakdown = bass * 0.7 + lead * 0.9                    # 브레이크다운(코드 빠짐)
    climax = bass * 1.05 + chords * 1.1 + lead * 1.15      # 클라이맥스

    def with_drums(sec, inten):
        d = build_drums(len(sec), inten)
        return sec + d

    song = np.concatenate([
        with_drums(intro, 0.0),        # 드럼 없이 긴장 시작
        with_drums(intro, 0.7),        # 드럼 진입
        with_drums(verse, 1.0),
        with_drums(main_theme, 1.0),
        with_drums(main_theme, 1.0),
        with_drums(breakdown, 0.6),    # 잠시 숨 고르기
        with_drums(main_theme, 1.0),
        with_drums(climax, 1.0),
        with_drums(climax, 1.0),
    ])

    # 클라이맥스 시작에 크래시 심벌 강조
    _add(song, crash(1.0), len(np.concatenate([intro, intro, verse,
                                               main_theme, main_theme,
                                               breakdown, main_theme])))

    # 소프트 클리핑 + 노멀라이즈
    song = np.tanh(song * 1.15)
    song = song / np.max(np.abs(song)) * 0.95

    # 페이드
    fi, fo = int(0.05 * SR), int(0.8 * SR)
    song[:fi] *= np.linspace(0, 1, fi)
    song[-fo:] *= np.linspace(1, 0, fo)

    out_path = "/Users/inkeun/언더테일처럼 노래만들기/boss_battle.wav"
    data = (song * 32767).astype(np.int16)
    with wave.open(out_path, 'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(data.tobytes())

    print(f"완성: {out_path}")
    print(f"길이: {len(song)/SR:.1f}초  |  BPM: {BPM}  |  분위기: 보스전 배틀 테마")


if __name__ == "__main__":
    main()
