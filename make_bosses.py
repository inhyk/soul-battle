# -*- coding: utf-8 -*-
"""
두 보스전용 오리지널 배틀 테마 생성.
- boss1_long.wav : D단조, BPM160, 웅장하고 길게 (약 2분 20초)
- boss2.wav      : A단조, BPM184, 더 빠르고 광기 어린 다른 스타일 (약 2분)
"""
import numpy as np
import wave

SR = 44100
NOTE_BASE = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
             'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}


def freq(note):
    if note is None:
        return 0.0
    name, octv = note[:-1], int(note[-1])
    n = NOTE_BASE[name] + (octv - 4) * 12 - 9
    return 440.0 * (2 ** (n / 12.0))


def saw(t, f):
    return 2.0 * (t * f - np.floor(0.5 + t * f)) if f else np.zeros_like(t)


def square(t, f, duty=0.5):
    if not f:
        return np.zeros_like(t)
    return np.where((t * f) % 1.0 < duty, 1.0, -1.0)


def tri(t, f):
    if not f:
        return np.zeros_like(t)
    ph = (t * f) % 1.0
    return 2.0 * np.abs(2.0 * ph - 1.0) - 1.0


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


def power_chord(root, dur, wave_fn, amp=0.3):
    name, octv = root[:-1], int(root[-1])
    r = NOTE_BASE[name]
    keys = list(NOTE_BASE.keys())
    fifth = keys[(r + 7) % 12] + str(octv + (r + 7) // 12)
    oct_up = name + str(octv + 1)
    n = int(dur * SR)
    buf = np.zeros(n)
    for nt in (root, fifth, oct_up):
        s = tone(nt, dur, wave_fn, amp=amp * 0.6, detune=10,
                 a=0.003, d=0.04, s=0.75, r=0.03)
        buf[:len(s)] += s[:n]
    return buf


def kick(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 140 * np.exp(-t * 32) + 48
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 16)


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


def fit(track, L):
    if len(track) < L:
        return np.concatenate([track, np.zeros(L - len(track))])
    return track[:L]


def save(song, path, bpm, tag):
    song = np.tanh(song * 1.15)
    song = song / np.max(np.abs(song)) * 0.95
    fi, fo = int(0.05 * SR), int(0.8 * SR)
    song[:fi] *= np.linspace(0, 1, fi)
    song[-fo:] *= np.linspace(1, 0, fo)
    data = (song * 32767).astype(np.int16)
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(data.tobytes())
    print(f"완성: {path}  |  {len(song)/SR:.1f}초  |  BPM {bpm}  |  {tag}")


# ===========================================================================
# 보스1 : D단조, BPM160, 웅장한 배틀 (길게)
# ===========================================================================
def make_boss1():
    np.random.seed(3)
    BPM = 160; BEAT = 60.0 / BPM; u = BEAT / 4.0
    bass_prog = ['D2', 'A#1', 'F1', 'C2', 'D2', 'A#1', 'C2', 'A1']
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
        out = []
        for root in bass_prog:
            for i in range(16):
                note = root if i % 4 != 2 else root[:-1] + str(int(root[-1]) + 1)
                out.append(tone(note, u, saw, amp=0.36, detune=8,
                                a=0.002, d=0.015, s=0.5, r=0.02))
        return np.concatenate(out)

    def build_chords():
        out = []
        pattern = [1, 0, 1, 1, 0, 1, 0, 1]
        for root in bass_prog:
            rname = root[:-1] + str(int(root[-1]) + 1)
            for hit in pattern:
                out.append(power_chord(rname, u * 2, saw, amp=0.22) if hit
                           else np.zeros(int(u * 2 * SR)))
        return np.concatenate(out)

    def build_lead():
        out = []
        for note, ticks in lead:
            dur = u * ticks
            out.append(np.zeros(int(dur * SR)) if note is None
                       else tone(note, dur, lambda t, f: square(t, f, 0.5),
                                 amp=0.24, detune=6, a=0.003, d=0.05, s=0.65, r=0.04))
        return np.concatenate(out)

    bass = build_bass(); chords = build_chords(); ld = build_lead()
    L = len(bass); chords, ld = fit(chords, L), fit(ld, L)

    intro = bass * 0.55 + chords * 0.5
    verse = bass + chords
    theme = bass + chords + ld
    brk = bass * 0.7 + ld * 0.9
    climax = bass * 1.05 + chords * 1.1 + ld * 1.15

    def wd(sec, inten):
        out = np.zeros(len(sec)); n = int(len(sec) / (u * SR))
        for i in range(n):
            pos = int(i * u * SR); b = i % 16
            if b % 4 == 0: _add(out, kick(u * 2) * inten, pos)
            if b in (4, 12): _add(out, snare(u * 2) * inten, pos)
            if b == 14 and inten > 0.9: _add(out, snare(u) * 0.8, pos)
            _add(out, hat(u) * inten, pos)
        return sec + out

    song = np.concatenate([
        wd(intro, 0.0), wd(intro, 0.7), wd(verse, 1.0),
        wd(theme, 1.0), wd(theme, 1.0), wd(brk, 0.6),
        wd(theme, 1.0), wd(verse, 1.0), wd(theme, 1.0),
        wd(climax, 1.0), wd(climax, 1.0), wd(theme, 0.9),
    ])
    save(song, "/Users/inkeun/언더테일처럼 노래만들기/boss1_long.wav", BPM, "보스1 웅장")


# ===========================================================================
# 보스2 : A단조, BPM184, 더 빠르고 광기 어린 다른 스타일
#   - 트라이앵글 리드 + 좁은 duty 스퀘어, 더블타임 하이햇, 반음계 하강
# ===========================================================================
def make_boss2():
    np.random.seed(9)
    BPM = 184; BEAT = 60.0 / BPM; u = BEAT / 4.0
    # 반음씩 조여오는 불안한 근음 진행
    bass_prog = ['A1', 'A1', 'G#1', 'G1', 'F#1', 'F1', 'E1', 'A1']
    # 광기 어린 빠른 리프 (A 하모닉 마이너, 트라이톤 강조)
    lead = [
        ('A5', 1), ('C6', 1), ('E6', 1), ('A6', 1), ('G#6', 2), ('E6', 2),
        ('F6', 1), ('E6', 1), ('D6', 1), ('C6', 1), ('B5', 2), ('A5', 2),
        ('A5', 1), ('B5', 1), ('C6', 1), ('D#6', 1), ('E6', 2), ('D#6', 2),
        ('E6', 1), ('D6', 1), ('C6', 1), ('B5', 1), ('A5', 4),
        ('E6', 1), ('E6', 1), ('F6', 2), ('E6', 1), ('D6', 1), ('C6', 2),
        ('B5', 1), ('C6', 1), ('D6', 1), ('E6', 1), ('F6', 2), ('G#6', 2),
        ('A6', 2), ('G#6', 1), ('F6', 1), ('E6', 2), ('D6', 1), ('C6', 1),
        ('B5', 1), ('A#5', 1), ('A5', 6),
    ]

    def build_bass():
        out = []
        for root in bass_prog:
            for i in range(16):
                # 옥타브 점프를 더 자주 (광기)
                note = root if i % 2 == 0 else root[:-1] + str(int(root[-1]) + 1)
                out.append(tone(note, u, saw, amp=0.34, detune=12,
                                a=0.001, d=0.012, s=0.45, r=0.015))
        return np.concatenate(out)

    def build_chords():
        out = []
        pattern = [1, 1, 0, 1, 1, 0, 1, 1]  # 더 촘촘한 스탭
        for root in bass_prog:
            rname = root[:-1] + str(int(root[-1]) + 1)
            for hit in pattern:
                out.append(power_chord(rname, u * 2, lambda t, f: square(t, f, 0.3),
                                       amp=0.18) if hit
                           else np.zeros(int(u * 2 * SR)))
        return np.concatenate(out)

    def build_lead():
        out = []
        for note, ticks in lead:
            dur = u * ticks
            # 트라이앵글+좁은 스퀘어 믹스로 날카롭게
            if note is None:
                out.append(np.zeros(int(dur * SR)))
            else:
                a = tone(note, dur, tri, amp=0.16, detune=4, a=0.002, d=0.04, s=0.6, r=0.03)
                b = tone(note, dur, lambda t, f: square(t, f, 0.25),
                         amp=0.13, detune=8, a=0.002, d=0.04, s=0.55, r=0.03)
                out.append(a[:len(b)] + b[:len(a)])
        return np.concatenate(out)

    bass = build_bass(); chords = build_chords(); ld = build_lead()
    L = len(bass); chords, ld = fit(chords, L), fit(ld, L)

    intro = bass * 0.5 + chords * 0.45
    verse = bass + chords
    theme = bass + chords + ld
    brk = bass * 0.6 + ld * 0.85
    climax = bass * 1.05 + chords * 1.1 + ld * 1.2

    def wd(sec, inten):
        out = np.zeros(len(sec)); n = int(len(sec) / (u * SR))
        for i in range(n):
            pos = int(i * u * SR); b = i % 16
            if b % 4 == 0: _add(out, kick(u * 2) * inten, pos)
            if b in (4, 12): _add(out, snare(u * 2) * inten, pos)
            # 더블타임 하이햇(매 16분 + 32분 살짝)
            _add(out, hat(u, decay=110) * inten, pos)
            if inten > 0.8:
                _add(out, hat(u * 0.5, decay=140) * 0.6 * inten, int(pos + u * 0.5 * SR))
            if b in (7, 15) and inten > 0.9: _add(out, snare(u) * 0.7, pos)
        return sec + out

    song = np.concatenate([
        wd(intro, 0.0), wd(intro, 0.8), wd(verse, 1.0),
        wd(theme, 1.0), wd(theme, 1.0), wd(brk, 0.6),
        wd(theme, 1.0), wd(climax, 1.0), wd(climax, 1.0),
        wd(theme, 0.9), wd(climax, 1.0),
    ])
    save(song, "/Users/inkeun/언더테일처럼 노래만들기/boss2.wav", BPM, "보스2 광기")


if __name__ == "__main__":
    make_boss1()
    make_boss2()
