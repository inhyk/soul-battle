# -*- coding: utf-8 -*-
"""
MEGALOVANIA 스타일 오리지널 칩튠 곡 생성기
- 질주하는 베이스라인 + 강렬한 리드 + 8bit 드럼
- 저작권이 있는 원곡 멜로디를 그대로 복제하지 않고, 같은 분위기의 오리지널 곡을 합성
"""
import numpy as np
import wave
import struct

SR = 44100          # 샘플레이트
BPM = 240           # MEGALOVANIA 느낌의 빠른 템포 (16분음표가 질주하는 느낌)
BEAT = 60.0 / BPM   # 1박(4분음표) 길이(초)

# ---------------------------------------------------------------------------
# 음이름 -> 주파수
# ---------------------------------------------------------------------------
NOTE_BASE = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
             'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}


def freq(note):
    """예: 'D4' -> 주파수(Hz). None이면 쉼표(0)."""
    if note is None:
        return 0.0
    name = note[:-1]
    octave = int(note[-1])
    semitone = NOTE_BASE[name] + (octave - 4) * 12  # A4=440 기준
    n = semitone - 9  # A4까지의 반음차
    return 440.0 * (2 ** (n / 12.0))


# ---------------------------------------------------------------------------
# 파형
# ---------------------------------------------------------------------------
def saw(t, f):
    if f == 0:
        return np.zeros_like(t)
    return 2.0 * (t * f - np.floor(0.5 + t * f))


def square(t, f, duty=0.5):
    if f == 0:
        return np.zeros_like(t)
    ph = (t * f) % 1.0
    return np.where(ph < duty, 1.0, -1.0)


def adsr(n, a=0.005, d=0.03, s=0.7, r=0.02):
    """간단 ADSR 엔벨로프."""
    env = np.ones(n)
    ai = min(int(a * SR), n)
    di = min(int(d * SR), n - ai)
    ri = min(int(r * SR), n)
    if ai > 0:
        env[:ai] = np.linspace(0, 1, ai)
    if di > 0:
        env[ai:ai + di] = np.linspace(1, s, di)
    env[ai + di:] = s
    if ri > 0:
        env[-ri:] = np.linspace(env[-ri], 0, ri)
    return env


def tone(note, dur, wave_fn, amp=0.3, detune=0.0, **env_kw):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq(note)
    if f == 0:
        return np.zeros(n)
    sig = wave_fn(t, f)
    if detune:
        sig = 0.5 * sig + 0.5 * wave_fn(t, f * (2 ** (detune / 1200.0)))
    return sig * adsr(n, **env_kw) * amp


# ---------------------------------------------------------------------------
# 드럼 (노이즈 기반)
# ---------------------------------------------------------------------------
def kick(dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 120 * np.exp(-t * 30) + 45
    sig = np.sin(2 * np.pi * f * t)
    return sig * np.exp(-t * 18) * 0.9


def snare(dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = np.random.uniform(-1, 1, n)
    body = np.sin(2 * np.pi * 180 * t) * 0.5
    return (noise * 0.7 + body) * np.exp(-t * 30) * 0.6


def hat(dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = np.random.uniform(-1, 1, n)
    return noise * np.exp(-t * 90) * 0.25


# ---------------------------------------------------------------------------
# 곡 구성
# ---------------------------------------------------------------------------
# 16분음표 단위 (u = BEAT/4)
u = BEAT / 4.0

# 베이스라인: MEGALOVANIA 특유의 "루트-루트-옥타브-5도-b6-5도-b7-루트" 식으로
# 화성이 반음씩 내려오며 긴장을 만드는 진행을 오리지널로 재구성 (D단조 계열)
# 각 마디는 8분음표 8개(=16분 16칸) 패턴. 4개의 서로 다른 근음 마디로 순환.
bass_roots = [
    ('D2', 'D3', 'A2', 'G#2'),   # 마디1
    ('C2', 'C3', 'G2', 'F#2'),   # 마디2
    ('A#1', 'A#2', 'F2', 'E2'),  # 마디3
    ('F1', 'F2', 'C2', 'B1'),    # 마디4 (반음 하강 긴장)
]

# 리드 멜로디: 베이스 근음 위에서 움직이는 오리지널 리프 (D 단음계 위주)
# 각 원소는 (음, 길이(16분음표 갯수))
lead_phrases = [
    [('D5', 2), ('D5', 1), ('D6', 3), ('A5', 3), (None, 1),
     ('G#5', 2), ('G5', 2), ('F5', 2), ('D5', 1), ('F5', 1), ('G5', 2)],
    [('C5', 2), ('C5', 1), ('D6', 3), ('A5', 3), (None, 1),
     ('G#5', 2), ('G5', 2), ('F5', 2), ('D5', 1), ('F5', 1), ('G5', 2)],
    [('A#4', 2), ('A#4', 1), ('D6', 3), ('A5', 3), (None, 1),
     ('G#5', 2), ('G5', 2), ('F5', 2), ('D5', 1), ('F5', 1), ('G5', 2)],
    [('F5', 2), ('E5', 2), ('D5', 2), ('C5', 2), ('A#4', 2),
     ('A4', 2), ('G4', 2), ('F4', 1), ('A4', 1), ('D5', 2)],
]


def build_bass():
    """마디당 16칸(16분음표), 8분음표마다 근음을 8번 연타하는 질주 베이스."""
    out = []
    for measure in bass_roots:
        # measure의 4개 근음을 2칸(=8분음표)씩 배치해 8개 노트로 채움
        seq = []
        for r in measure:
            seq += [r, r]  # 각 근음 8분음표 2번
        for note in seq:
            out.append(tone(note, u * 2, saw, amp=0.34,
                            a=0.002, d=0.02, s=0.55, r=0.03, detune=8))
    return np.concatenate(out)


def build_lead():
    out = []
    for phrase in lead_phrases:
        for note, ticks in phrase:
            dur = u * ticks
            if note is None:
                out.append(np.zeros(int(dur * SR)))
            else:
                out.append(tone(note, dur, lambda t, f: square(t, f, 0.5),
                                amp=0.26, a=0.003, d=0.04, s=0.6, r=0.03,
                                detune=6))
    return np.concatenate(out)


def build_drums(total_len):
    """마디당 16칸 기준 킥/스네어/하이햇 패턴을 곡 전체 길이에 맞춰 반복."""
    out = np.zeros(total_len)
    step = u  # 16분음표 한 칸
    n_steps = int(total_len / (step * SR))
    for i in range(n_steps):
        pos = int(i * step * SR)
        beat16 = i % 16
        # 킥: 매 8분음표 앞머리 강박
        if beat16 % 4 == 0:
            s = kick(step * 2)
            _add(out, s, pos)
        # 스네어: 2, 4박 뒷박
        if beat16 in (4, 12):
            s = snare(step * 2)
            _add(out, s, pos)
        # 하이햇: 매 16분음표
        h = hat(step)
        _add(out, h, pos)
    return out


def _add(buf, sig, pos):
    end = min(pos + len(sig), len(buf))
    buf[pos:end] += sig[:end - pos]


# ---------------------------------------------------------------------------
# 믹스 & 저장
# ---------------------------------------------------------------------------
def main():
    np.random.seed(7)
    # 한 사이클(4마디)을 만들고 인트로/전개/클라이맥스로 3번 반복
    bass_cycle = build_bass()
    lead_cycle = build_lead()

    # 길이 정렬 (베이스 기준으로 맞춤)
    L = len(bass_cycle)
    if len(lead_cycle) < L:
        lead_cycle = np.concatenate([lead_cycle, np.zeros(L - len(lead_cycle))])
    else:
        lead_cycle = lead_cycle[:L]

    sections = []
    # 인트로: 베이스만
    sections.append(bass_cycle * 0.9)
    # 전개: 베이스 + 리드
    sections.append(bass_cycle + lead_cycle)
    # 클라이맥스: 베이스 + 리드(옥타브 강조) 2회
    sections.append(bass_cycle + lead_cycle * 1.1)
    sections.append(bass_cycle + lead_cycle * 1.1)

    song = np.concatenate(sections)

    # 드럼 (인트로 제외하고 두 번째 섹션부터)
    drums = build_drums(len(song))
    drum_gate = np.ones(len(song))
    drum_gate[:L] = 0.0  # 인트로엔 드럼 없음
    song = song + drums * drum_gate

    # 노멀라이즈 + 소프트 클리핑
    song = np.tanh(song * 1.2)
    song = song / np.max(np.abs(song)) * 0.95

    # 페이드아웃
    fade = int(0.4 * SR)
    song[-fade:] *= np.linspace(1, 0, fade)

    # WAV 저장 (16bit mono)
    out_path = "/Users/inkeun/언더테일처럼 노래만들기/megalovania_style.wav"
    data = (song * 32767).astype(np.int16)
    with wave.open(out_path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(data.tobytes())

    dur = len(song) / SR
    print(f"완성: {out_path}")
    print(f"길이: {dur:.1f}초  |  BPM: {BPM}  |  섹션: {len(sections)}개")


if __name__ == "__main__":
    main()
