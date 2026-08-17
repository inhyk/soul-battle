# -*- coding: utf-8 -*-
"""
보스3 (W.D. 개스터) 테마 — 불길하고 글리치한 스타일.
- 트라이톤 드론 + 종소리 모티프 + 비트크러시 글리치 블립 + 무거운 드럼
"""
import numpy as np
import wave

SR = 44100
BPM = 128
BEAT = 60.0 / BPM
u = BEAT / 4.0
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


def adsr(n, a=0.004, d=0.03, s=0.7, r=0.02):
    env = np.ones(n)
    ai = min(int(a * SR), n); di = min(int(d * SR), max(0, n - ai)); ri = min(int(r * SR), n)
    if ai > 0: env[:ai] = np.linspace(0, 1, ai)
    if di > 0: env[ai:ai+di] = np.linspace(1, s, di)
    env[ai+di:] = s
    if ri > 0: env[-ri:] = np.linspace(env[-ri], 0, ri)
    return env


def bell(note, dur, amp=0.3):
    """종소리풍(불길): 배음 + 트라이톤 살짝 섞어 불협."""
    n = int(dur * SR); t = np.arange(n) / SR
    f = freq(note)
    if not f: return np.zeros(n)
    sig = (np.sin(2*np.pi*f*t)
           + 0.5*np.sin(2*np.pi*f*2.01*t)
           + 0.3*np.sin(2*np.pi*f*2.76*t)     # 불협 배음
           + 0.2*np.sin(2*np.pi*f*5.4*t))
    env = np.exp(-t*3.0)
    return sig * env * amp


def drone(note, dur, amp=0.16):
    n = int(dur * SR); t = np.arange(n) / SR
    f = freq(note)
    if not f: return np.zeros(n)
    sig = saw(t, f)*0.6 + saw(t, f*1.007)*0.5
    lfo = 1 + 0.25*np.sin(2*np.pi*0.7*t)       # 느린 트레몰로
    env = np.ones(n); fd = int(min(0.3*SR, n/2))
    env[:fd] = np.linspace(0,1,fd); env[-fd:] = np.linspace(1,0,fd)
    return sig * lfo * env * amp


def tone(note, dur, wave_fn, amp=0.3, detune=0.0, **kw):
    n = int(dur * SR); t = np.arange(n)/SR; f = freq(note)
    if not f: return np.zeros(n)
    sig = wave_fn(t, f)
    if detune: sig = 0.5*sig + 0.5*wave_fn(t, f*(2**(detune/1200.0)))
    return sig * adsr(n, **kw) * amp


def glitch(dur, amp=0.22):
    """비트크러시 글리치 블립: 랜덤 피치 스퀘어를 거칠게 양자화."""
    n = int(dur * SR); t = np.arange(n)/SR
    fset = [220, 311, 415, 466, 622, 831, 100, 1245]
    f = fset[np.random.randint(len(fset))]
    sig = square(t, f, np.random.choice([0.25, 0.5, 0.12]))
    # 샘플 홀드로 다운샘플(비트크러시 느낌)
    hold = np.random.choice([6, 10, 16])
    sig = sig[::hold].repeat(hold)[:n]
    sig = np.round(sig*2)/2
    env = np.exp(-t*22)
    return sig * env * amp


def kick(dur):
    n = int(dur*SR); t = np.arange(n)/SR
    f = 150*np.exp(-t*30)+42
    return np.sin(2*np.pi*f*t)*np.exp(-t*14)


def tom(dur, base=110):
    n = int(dur*SR); t = np.arange(n)/SR
    f = base*np.exp(-t*8)+base*0.6
    return np.sin(2*np.pi*f*t)*np.exp(-t*10)*0.8


def snare(dur):
    n = int(dur*SR); t = np.arange(n)/SR
    return (np.random.uniform(-1,1,n)*0.8 + np.sin(2*np.pi*180*t)*0.4)*np.exp(-t*24)*0.6


def _add(buf, sig, pos):
    end = min(pos+len(sig), len(buf)); buf[pos:end] += sig[:end-pos]


def fit(track, L):
    return np.concatenate([track, np.zeros(L-len(track))]) if len(track) < L else track[:L]


def main():
    np.random.seed(42)
    # 트라이톤 드론 진행 (C#2 <-> G2), 8마디
    drone_prog = ['C#2','C#2','G2','G2','C2','C2','F#2','C#2']
    # 종소리 모티프 (불길하게 느리게)
    motif = [
        ('C#5', 4), ('G4', 4), ('C5', 4), (None, 4),
        ('C#5', 2), ('D5', 2), ('C#5', 2), ('G4', 2), ('A4', 4), (None, 4),
        ('F5', 4), ('E5', 4), ('C#5', 4), (None, 4),
        ('G4', 2), ('C5', 2), ('C#5', 2), ('E5', 2), ('C#5', 8),
    ]
    # 클라이맥스용 빠른 아르페지오 (C# 디미니시)
    arp_notes = ['C#5','E5','G5','A#5','G5','E5']

    def build_drone():
        out = []
        for nt in drone_prog:
            out.append(drone(nt, BEAT*4, amp=0.18))
        return np.concatenate(out)

    def build_motif():
        out = []
        for note, ticks in motif:
            dur = u*ticks
            out.append(np.zeros(int(dur*SR)) if note is None else bell(note, dur, amp=0.30))
        return np.concatenate(out)

    def build_glitch(L, density):
        out = np.zeros(L)
        step = int(u*SR)
        for i in range(0, L-step, step):
            if np.random.random() < density:
                _add(out, glitch(u*np.random.choice([1,2]), amp=0.2), i)
        return out

    def build_arp(L):
        out = []
        i = 0
        while len(np.concatenate(out) if out else np.zeros(0)) < L:
            nt = arp_notes[i % len(arp_notes)]
            out.append(tone(nt, u, lambda t,f: square(t,f,0.3), amp=0.16, detune=6,
                            a=0.002, d=0.03, s=0.5, r=0.02))
            i += 1
        return fit(np.concatenate(out), L)

    def drums(L, mode):
        out = np.zeros(L); n = int(L/(u*SR))
        for i in range(n):
            pos = int(i*u*SR); b = i % 16
            if mode == 'heavy':
                if b % 8 == 0: _add(out, kick(u*3), pos)
                if b in (6,10): _add(out, tom(u*2, base=90+30*(b==10)), pos)
                if b in (4,12): _add(out, snare(u*2), pos)
            elif mode == 'climax':
                if b % 4 == 0: _add(out, kick(u*2), pos)
                if b in (4,12): _add(out, snare(u*2), pos)
                if b % 2 == 0: _add(out, tom(u, base=140), pos)
        return out

    drn = build_drone(); mot = build_motif()
    L = len(drn); mot = fit(mot, L)

    # 섹션들
    intro = drn*0.9 + build_glitch(L, 0.15)                       # 드론+간헐 글리치
    build = drn + mot*0.8 + build_glitch(L, 0.25)                 # 모티프 등장
    theme = drn + mot + build_glitch(L, 0.35) + drums(L,'heavy')  # 무거운 드럼
    chaos = drn*0.8 + build_arp(L)*1.0 + build_glitch(L, 0.6) + drums(L,'climax')  # 광란
    outro = drn*0.9 + mot*0.7 + build_glitch(L, 0.2)

    song = np.concatenate([intro, build, theme, theme, chaos, chaos, theme, outro])

    song = np.tanh(song*1.2)
    song = song / np.max(np.abs(song)) * 0.95
    fi, fo = int(0.1*SR), int(1.0*SR)
    song[:fi] *= np.linspace(0,1,fi); song[-fo:] *= np.linspace(1,0,fo)

    out_path = "/Users/inkeun/언더테일처럼 노래만들기/boss3.wav"
    data = (song*32767).astype(np.int16)
    with wave.open(out_path,'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(data.tobytes())
    print(f"완성: {out_path}  |  {len(song)/SR:.1f}초  |  BPM {BPM}  |  개스터(불길/글리치)")


if __name__ == "__main__":
    main()
