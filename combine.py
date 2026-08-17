# -*- coding: utf-8 -*-
"""
잔잔한 테마 + 보스전 테마를 하나의 곡으로 이어붙이기.
- 잔잔한 도입 -> 크로스페이드 전환 -> 보스전 폭발
"""
import numpy as np
import wave

SR = 44100
GENTLE = "/Users/inkeun/언더테일처럼 노래만들기/gentle_theme.wav"
BOSS = "/Users/inkeun/언더테일처럼 노래만들기/boss_battle.wav"
OUT = "/Users/inkeun/언더테일처럼 노래만들기/story_gentle_to_boss.wav"


def read_wav(path):
    with wave.open(path, 'r') as wf:
        n = wf.getnframes()
        data = np.frombuffer(wf.readframes(n), dtype=np.int16)
    return data.astype(np.float64) / 32767.0


def main():
    g = read_wav(GENTLE)
    b = read_wav(BOSS)

    # 잔잔한 파트: 앞부분을 사용해 이야기 도입 (약 70초까지만)
    g = g[:int(70 * SR)]

    # 전환: 잔잔한 파트 끝 4초를 페이드아웃하며 긴장감 조성
    xf = int(4 * SR)
    g[-xf:] *= np.linspace(1, 0, xf)

    # 보스전 시작 2초를 페이드인 (크래시처럼 치고 들어옴)
    fin = int(1.5 * SR)
    b[:fin] *= np.linspace(0, 1, fin)

    # 전환부에서 살짝 겹치기 (크로스페이드)
    overlap = int(2 * SR)
    head = g[:-overlap]
    tail = g[-overlap:] + b[:overlap]
    rest = b[overlap:]
    song = np.concatenate([head, tail, rest])

    # 소프트 클리핑 + 노멀라이즈
    song = np.tanh(song * 1.05)
    song = song / np.max(np.abs(song)) * 0.95

    data = (song * 32767).astype(np.int16)
    with wave.open(OUT, 'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(data.tobytes())

    print(f"완성: {OUT}")
    print(f"길이: {len(song)/SR:.1f}초  |  구성: 잔잔한 도입 -> 전환 -> 보스전")


if __name__ == "__main__":
    main()
