#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time

import numpy as np
import pygame
import pygame.sndarray as sndarray

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# === finger/wrist スクリプトと同じパラメータ類 ===
FREQ_MIN   = 50.00   # 例: C3付近
FREQ_MAX   = 600.00  # 例: B4付近
WAVE_TYPE  = 'square'  # 'square' | 'saw' | 'triangle' | 'pulse'
PULSE_DUTY = 0.5       # 'pulse' のときのみ
CHUNK_DUR  = 0.04      # 1チャンク長(秒)
VOLUME     = 0.5       # 出力音量 0.0〜1.0

# ミキサー初期化（finger/wrist スクリプトと同じスタイル）
pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=1024)
pygame.mixer.init()
CHANNEL = pygame.mixer.Channel(0)

# 位相・前回周波数（チャンク跨ぎの連続性のため）
_phase = 0.0
_prev_freq = None


def norm01_to_angle_deg(norm_value: float) -> float:
    """
    hand_norm(0〜1) → 0〜90度 にマッピング
    """
    n = float(np.clip(norm_value, 0.0, 1.0))
    return n * 90.0


def angle_to_freq(angle_deg: float) -> float:
    """
    0〜90度 → FREQ_MIN〜FREQ_MAX に線形マッピング
    """
    a = max(0.0, min(90.0, float(angle_deg)))
    return float(FREQ_MIN + (FREQ_MAX - FREQ_MIN) * (a / 90.0))


def _generate_wave_chunk(
    freq: float,
    phase0: float,
    duration: float = CHUNK_DUR,
    volume: float = VOLUME,
    wave_type: str = WAVE_TYPE,
    duty: float = PULSE_DUTY,
):
    """
    finger/wrist スクリプトと同じ方式で、1チャンク分の波形を作る。
    """
    global _prev_freq

    sr, _, ch = pygame.mixer.get_init()
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float32) / sr

    if _prev_freq is None:
        _prev_freq = freq
    f_t = _prev_freq + (freq - _prev_freq) * (t / max(duration, 1e-9))
    _prev_freq = freq

    phi = phase0 + 2 * np.pi * np.cumsum(f_t) / sr

    nyq = sr / 2.0
    if wave_type == 'square':
        ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, 2, dtype=np.int32)
        if len(ks) == 0:
            ks = np.array([1], dtype=np.int32)
        wave = np.sum([(1.0 / k) * np.sin(k * phi) for k in ks], axis=0)
        wave /= np.sum(1.0 / ks)
    elif wave_type == 'saw':
        ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, dtype=np.int32)
        if len(ks) == 0:
            ks = np.array([1], dtype=np.int32)
        signs = ((-1.0) ** (ks + 1)).astype(np.float32)
        wave = np.sum([(signs[i] / k) * np.sin(k * phi) for i, k in enumerate(ks)], axis=0)
        wave /= np.sum(np.abs(signs / ks))
    elif wave_type == 'triangle':
        ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, 2, dtype=np.int32)
        if len(ks) == 0:
            ks = np.array([1], dtype=np.int32)
        m = (ks - 1) // 2
        coeff = ((-1.0) ** m) / (ks.astype(np.float32) ** 2)
        wave = np.sum([coeff[i] * np.sin(k * phi) for i, k in enumerate(ks)], axis=0)
        wave /= np.sum(np.abs(coeff))
    elif wave_type == 'pulse':
        d = float(np.clip(duty, 0.01, 0.99))
        phase01 = (phi / (2 * np.pi)) % 1.0
        wave = np.where(phase01 < d, 1.0, -1.0).astype(np.float32)
    else:
        wave = np.sin(phi)

    fade = max(1, int(0.002 * sr))
    if fade * 2 < n:
        wave[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wave[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    wave_i16 = (wave * (32767 * volume)).astype(np.int16)
    if ch == 2:
        wave_i16 = np.column_stack([wave_i16, wave_i16])

    next_phase = float(phi[-1] % (2 * np.pi))
    sound = sndarray.make_sound(wave_i16)
    return sound, next_phase


class HandMusicNode(Node):
    def __init__(self):
        super().__init__("hand_music")

        self.sub = self.create_subscription(
            Float32MultiArray,
            "hand_norm",
            self.callback_hand_norm,
            10,
        )

        self.get_logger().info(
            "HandMusicNode started. Subscribing to 'hand_norm' (0→50Hzも鳴らす設定)."
        )

        self._phase_local = 0.0

    def callback_hand_norm(self, msg: Float32MultiArray):
        global _phase, _prev_freq

        if not msg.data:
            return

        # === 1) 「手なし」判定：全て -1.0 ならミュート ===
        if all(v < 0.0 for v in msg.data):
            if CHANNEL.get_busy():
                CHANNEL.stop()
            _prev_freq = None  # 次回の補間リセット
            return

        # === 2) 有効データ：0〜1 をそのまま使う（0 でも鳴らす） ===
        mean_norm = float(np.mean(msg.data))

        # 0〜1 にクリップ（0はOK、ここでは無音にしない）
        mean_norm = float(np.clip(mean_norm, 0.0, 1.0))

        angle_deg = norm01_to_angle_deg(mean_norm)  # 0〜90°
        freq = angle_to_freq(angle_deg)             # 50〜600Hz

        snd, _phase = _generate_wave_chunk(freq, _phase)
        self._phase_local = _phase

        if not CHANNEL.get_busy():
            CHANNEL.play(snd)
        else:
            if CHANNEL.get_queue() is None:
                CHANNEL.queue(snd)

    def destroy_node(self):
        try:
            if CHANNEL.get_busy():
                CHANNEL.stop()
        except Exception:
            pass
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandMusicNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()


