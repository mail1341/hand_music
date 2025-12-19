#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pygame
import pygame.sndarray as sndarray

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class HandMusicNode(Node):
    def __init__(self):
        super().__init__("hand_music")

        # ===== parameters =====
        self.topic_in  = self.declare_parameter("topic_in", "/hand_norm").value
        self.freq_min  = float(self.declare_parameter("freq_min", 50.0).value)
        self.freq_max  = float(self.declare_parameter("freq_max", 600.0).value)
        self.wave_type = self.declare_parameter("wave_type", "square").value  # square/saw/triangle/pulse/sine
        self.pulse_duty = float(self.declare_parameter("pulse_duty", 0.5).value)
        self.chunk_dur  = float(self.declare_parameter("chunk_dur", 0.04).value)
        self.volume     = float(self.declare_parameter("volume", 0.5).value)

        # 音が止まる条件（手なし判定）
        self.mute_when_all_negative = bool(self.declare_parameter("mute_when_all_negative", True).value)

        # ===== pygame init =====
        # もともと pre_init/init していた部分を、クラス内に集約 :contentReference[oaicite:3]{index=3}
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=1024)
        pygame.mixer.init()
        self.channel = pygame.mixer.Channel(0)

        # 位相・前回周波数（グローバルをやめる）
        self._phase = 0.0
        self._prev_freq = None

        # 最新の hand_norm を保持（callbackは保存だけ）
        self._latest_norm = None  # float in [0,1] or None
        self._no_hand = True

        self.sub = self.create_subscription(
            Float32MultiArray,
            self.topic_in,
            self._cb_hand_norm,
            10,
        )

        # タイマーで一定周期で生成（chunk_dur と同じくらいが安全）
        tick = max(self.chunk_dur * 0.9, 0.01)
        self.timer = self.create_timer(tick, self._tick_sound)

        self.get_logger().info(f"HandMusicNode: subscribe {self.topic_in}, tick={tick:.3f}s")

    def _cb_hand_norm(self, msg: Float32MultiArray):
        if not msg.data:
            self._no_hand = True
            self._latest_norm = None
            return

        if self.mute_when_all_negative and all(v < 0.0 for v in msg.data):
            self._no_hand = True
            self._latest_norm = None
            return

        mean_norm = float(np.mean(msg.data))
        mean_norm = float(np.clip(mean_norm, 0.0, 1.0))
        self._latest_norm = mean_norm
        self._no_hand = False

    def _norm_to_freq(self, norm01: float) -> float:
        # 0〜1 → freq_min〜freq_max
        n = float(np.clip(norm01, 0.0, 1.0))
        return float(self.freq_min + (self.freq_max - self.freq_min) * n)

    def _generate_wave_chunk(self, freq: float):
        sr, _, ch = pygame.mixer.get_init()
        n = int(sr * self.chunk_dur)
        t = np.arange(n, dtype=np.float32) / sr

        if self._prev_freq is None:
            self._prev_freq = freq
        f_t = self._prev_freq + (freq - self._prev_freq) * (t / max(self.chunk_dur, 1e-9))
        self._prev_freq = freq

        phi = self._phase + 2 * np.pi * np.cumsum(f_t) / sr

        nyq = sr / 2.0
        wt = self.wave_type.lower()

        if wt == "square":
            ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, 2, dtype=np.int32)
            if len(ks) == 0:
                ks = np.array([1], dtype=np.int32)
            wave = np.sum([(1.0 / k) * np.sin(k * phi) for k in ks], axis=0)
            wave /= np.sum(1.0 / ks)
        elif wt == "saw":
            ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, dtype=np.int32)
            if len(ks) == 0:
                ks = np.array([1], dtype=np.int32)
            signs = ((-1.0) ** (ks + 1)).astype(np.float32)
            wave = np.sum([(signs[i] / k) * np.sin(k * phi) for i, k in enumerate(ks)], axis=0)
            wave /= np.sum(np.abs(signs / ks))
        elif wt == "triangle":
            ks = np.arange(1, int(nyq // max(freq, 1.0)) + 1, 2, dtype=np.int32)
            if len(ks) == 0:
                ks = np.array([1], dtype=np.int32)
            m = (ks - 1) // 2
            coeff = ((-1.0) ** m) / (ks.astype(np.float32) ** 2)
            wave = np.sum([coeff[i] * np.sin(k * phi) for i, k in enumerate(ks)], axis=0)
            wave /= np.sum(np.abs(coeff))
        elif wt == "pulse":
            d = float(np.clip(self.pulse_duty, 0.01, 0.99))
            phase01 = (phi / (2 * np.pi)) % 1.0
            wave = np.where(phase01 < d, 1.0, -1.0).astype(np.float32)
        else:
            wave = np.sin(phi)

        # クリック対策のフェード
        fade = max(1, int(0.002 * sr))
        if fade * 2 < n:
            wave[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wave[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        vol = float(_clamp(self.volume, 0.0, 1.0))
        wave_i16 = (wave * (32767 * vol)).astype(np.int16)
        if ch == 2:
            wave_i16 = np.column_stack([wave_i16, wave_i16])

        self._phase = float(phi[-1] % (2 * np.pi))
        return sndarray.make_sound(wave_i16)

    def _tick_sound(self):
        # 手なし → ミュート
        if self._no_hand or self._latest_norm is None:
            if self.channel.get_busy():
                self.channel.stop()
            self._prev_freq = None
            return

        freq = self._norm_to_freq(self._latest_norm)
        snd = self._generate_wave_chunk(freq)

        if not self.channel.get_busy():
            self.channel.play(snd)
        else:
            if self.channel.get_queue() is None:
                self.channel.queue(snd)

    def destroy_node(self):
        try:
            if self.channel.get_busy():
                self.channel.stop()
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
