# -*- coding: utf-8 -*-
"""
잔잔하고 감성적인 오리지널 곡 생성기 (언더테일의 따뜻한 테마 계열)
- 부드러운 피아노풍 멜로디 + 따뜻한 패드 + 아르페지오
- 앞서 만든 공격적인 칩튠과 정반대 분위기
"""
import numpy as np
import wave

SR = 44100
BPM = 74                 # 느리고 서정적인 템포
BEAT = 60.0 / BPM        # 4분음표 길이(초)

NOTE_BASE = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
             'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}


def freq(note):
    if note is None:
        return 0.0
    name, octave = note[:-1], int(note[-1])
    n = NOTE_BASE[name] + (octave - 4) * 12 - 9
    return 440.0 * (2 ** (n / 12.0))


# ---------------------------------------------------------------------------
# 피아노풍 음색: 여러 배음의 사인파 + 부드러운 감쇠
# ---------------------------------------------------------------------------
def piano(note, dur, amp=0.3):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq(note)
    if f == 0:
        return np.zeros(n)
    # 배음 구성 (피아노 느낌)
    partials = [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.12), (5, 0.06)]
    sig = np.zeros(n)
    for h, a in partials:
        sig += a * np.sin(2 * np.pi * f * h * t)
    # 어택은 빠르고 감쇠는 자연스럽게 (피아노 특유)
    env = np.exp(-t * 2.2)
    atk = int(0.006 * SR)
    if atk > 0:
        env[:atk] *= np.linspace(0, 1, atk)
    return sig * env * amp


def pad(note, dur, amp=0.12):
    """따뜻한 패드: 살짝 디튠된 사인/삼각 조합, 느린 페이드."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq(note)
    if f == 0:
        return np.zeros(n)
    sig = (np.sin(2 * np.pi * f * t)
           + 0.5 * np.sin(2 * np.pi * f * 1.005 * t)
           + 0.3 * np.sin(2 * np.pi * f * 2 * t))
    env = np.ones(n)
    fade = int(min(0.4 * SR, n / 2))
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    # 은은한 트레몰로
    env *= 1 + 0.05 * np.sin(2 * np.pi * 4 * t)
    return sig * env * amp


# ---------------------------------------------------------------------------
# 곡 구성 (C장조 기반의 서정적 진행: C - G/B - Am - F)
# ---------------------------------------------------------------------------
# 멜로디: (음, 박자수)  — 4/4, 한 마디 = 4박
melody = [
    # 마디1 (C)
    ('E5', 1), ('G5', 1), ('C6', 1.5), ('B5', 0.5),
    # 마디2 (G/B)
    ('A5', 1), ('G5', 1), ('E5', 2),
    # 마디3 (Am)
    ('E5', 1), ('A5', 1), ('C6', 1.5), ('B5', 0.5),
    # 마디4 (F)
    ('A5', 1), ('G5', 1), ('F5', 2),
    # 마디5 (C)
    ('E5', 1), ('G5', 1), ('C6', 1), ('D6', 1),
    # 마디6 (G)
    ('E6', 1.5), ('D6', 0.5), ('B5', 2),
    # 마디7 (Am -> F)
    ('C6', 1), ('B5', 1), ('A5', 1), ('G5', 1),
    # 마디8 (F -> G, 해결)
    ('F5', 1), ('E5', 1), ('D5', 1), ('C5', 1),
]

# 화음(패드) 진행: 마디당 4박 코드
chords = [
    ['C3', 'E3', 'G3'],   # C
    ['B2', 'D3', 'G3'],   # G/B
    ['A2', 'C3', 'E3'],   # Am
    ['F2', 'A2', 'C3'],   # F
    ['C3', 'E3', 'G3'],   # C
    ['G2', 'B2', 'D3'],   # G
    ['A2', 'C3', 'E3'],   # Am
    ['F2', 'A2', 'C3'],   # F
]

# 아르페지오(왼손): 마디 코드의 음을 8분음표로 잔잔하게
arp_pattern_idx = [0, 1, 2, 1, 0, 1, 2, 1]  # 코드 내 음 인덱스


def build_melody():
    out = []
    for note, beats in melody:
        out.append(piano(note, BEAT * beats, amp=0.32))
    return np.concatenate(out)


def build_pad():
    out = []
    for ch in chords:
        seg = np.zeros(int(BEAT * 4 * SR))
        for note in ch:
            p = pad(note, BEAT * 4, amp=0.10)
            seg[:len(p)] += p[:len(seg)]
        out.append(seg)
    return np.concatenate(out)


def build_arp():
    out = []
    eighth = BEAT / 2
    for ch in chords:
        for idx in arp_pattern_idx:
            note = ch[idx % len(ch)]
            # 한 옥타브 올려 반짝이게
            hi = note[:-1] + str(int(note[-1]) + 1)
            out.append(piano(hi, eighth, amp=0.10))
    return np.concatenate(out)


def mix_to_length(tracks):
    L = max(len(t) for t in tracks)
    buf = np.zeros(L)
    for t in tracks:
        buf[:len(t)] += t
    return buf


def main():
    mel = build_melody()
    pd = build_pad()
    arp = build_arp()

    # 기본 섹션(멜로디+패드+아르페지오)
    section = mix_to_length([mel, pd, arp])
    # 변주: 멜로디 없이 아르페지오를 두 배로 살린 잔잔한 브릿지
    bridge = mix_to_length([pd, arp * 1.4]) * 0.9
    # 도입: 패드+아르페지오만 (조용하게 시작)
    intro = mix_to_length([pd, arp]) * 0.75
    # 아웃트로: 멜로디를 살짝 여리게 한 번 더
    outro = mix_to_length([mel * 0.85, pd, arp]) * 0.9

    # 전체 구성 (길게):
    # 도입 -> 본편 -> 본편 -> 브릿지(변주) -> 본편 -> 본편 -> 아웃트로
    song = np.concatenate([intro, section, section, bridge,
                           section, section, outro])

    # 부드러운 리버브 느낌(짧은 딜레이 합성)
    delay = int(0.18 * SR)
    echo = np.zeros_like(song)
    echo[delay:] = song[:-delay] * 0.25
    song = song + echo

    # 노멀라이즈 + 소프트 클리핑
    song = np.tanh(song * 1.1)
    song = song / np.max(np.abs(song)) * 0.92

    # 페이드 인/아웃
    fi, fo = int(0.5 * SR), int(1.2 * SR)
    song[:fi] *= np.linspace(0, 1, fi)
    song[-fo:] *= np.linspace(1, 0, fo)

    out_path = "/Users/inkeun/언더테일처럼 노래만들기/gentle_theme.wav"
    data = (song * 32767).astype(np.int16)
    with wave.open(out_path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(data.tobytes())

    print(f"완성: {out_path}")
    print(f"길이: {len(song)/SR:.1f}초  |  BPM: {BPM}  |  분위기: 잔잔한 감성 피아노")


if __name__ == "__main__":
    main()
