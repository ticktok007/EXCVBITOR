"""TensorFlow/Keras-style terminal progress bars with round timestamps and ETA."""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in seconds as a compact human-readable string."""
    secs = max(0, round(seconds))
    hours, rem = divmod(secs, 3600)
    minutes, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {sec:02d}s"
    if minutes > 0:
        return f"{minutes}m {sec:02d}s"
    return f"{sec}s"


def render_keras_bar(current: int, total: int, width: int = 30) -> str:
    """Render a TensorFlow/Keras-style progress bar, e.g. ``[===========>..........]``."""
    if total <= 0:
        return "[" + ("." * width) + "]"
    clamped = min(max(current, 0), total)
    if clamped >= total:
        return "[" + ("=" * width) + "]"
    filled = int((clamped / total) * width)
    if filled == 0:
        return "[" + (">" if clamped > 0 else ".") + ("." * (width - 1)) + "]"
    return "[" + ("=" * (filled - 1)) + ">" + ("." * (width - filled)) + "]"


class RoundProgressTracker:
    """Prints Keras-style in-round progress bars, wall-clock timestamps, and multi-seed ETA."""

    def __init__(
        self,
        *,
        total_seeds: int,
        rounds_per_seed: int,
        n_clients: int,
        bar_width: int = 28,
    ) -> None:
        self.total_seeds = max(total_seeds, 1)
        self.rounds_per_seed = max(rounds_per_seed, 1)
        self.n_clients = max(n_clients, 1)
        self.bar_width = bar_width
        self._completed_round_secs: list[float] = []
        self._last_line_len = 0

    def _now_str(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _avg_round_secs(self, fallback_round_secs: float | None = None) -> float | None:
        if self._completed_round_secs:
            return sum(self._completed_round_secs) / len(self._completed_round_secs)
        return fallback_round_secs

    def _write_inline(self, text: str) -> None:
        pad = max(self._last_line_len - len(text), 0)
        sys.stdout.write("\r" + text + (" " * pad))
        sys.stdout.flush()
        self._last_line_len = len(text)

    def _write_final(self, text: str) -> None:
        pad = max(self._last_line_len - len(text), 0)
        sys.stdout.write("\r" + text + (" " * pad) + "\n")
        sys.stdout.flush()
        self._last_line_len = 0

    def start_round(
        self,
        *,
        seed: int,
        seed_idx: int,
        round_num: int,
        round_lr: float,
    ) -> float:
        """Display the initial empty Keras bar for ``round_num`` and return ``perf_counter()``."""
        t0 = time.perf_counter()
        bar = render_keras_bar(0, self.n_clients, self.bar_width)
        line = (
            f"[{self._now_str()}] Seed {seed} ({seed_idx}/{self.total_seeds}) | "
            f"Round {round_num:02d}/{self.rounds_per_seed:02d}  "
            f"0/{self.n_clients:02d} {bar} - lr: {round_lr:.4f}"
        )
        self._write_inline(line)
        return t0

    def update_client(
        self,
        *,
        seed: int,
        seed_idx: int,
        round_num: int,
        client_done: int,
        round_start: float,
        train_loss: float,
        train_acc: float,
    ) -> None:
        """Advance the in-round Keras bar after each client finishes local training."""
        elapsed = time.perf_counter() - round_start
        est_round_total = (elapsed / max(client_done, 1)) * self.n_clients
        rem_in_round = max(est_round_total - elapsed, 0.0)

        avg_r = self._avg_round_secs(fallback_round_secs=est_round_total)
        rem_rounds_seed = self.rounds_per_seed - round_num
        rem_rounds_all = rem_rounds_seed + (self.total_seeds - seed_idx) * self.rounds_per_seed

        eta_seed = rem_in_round + (avg_r or 0.0) * rem_rounds_seed
        eta_all = rem_in_round + (avg_r or 0.0) * rem_rounds_all

        bar = render_keras_bar(client_done, self.n_clients, self.bar_width)
        line = (
            f"[{self._now_str()}] Seed {seed} ({seed_idx}/{self.total_seeds}) | "
            f"Round {round_num:02d}/{self.rounds_per_seed:02d} "
            f"{client_done:02d}/{self.n_clients:02d} {bar} - {format_duration(elapsed)} - "
            f"c_loss: {train_loss:.4f} - c_acc: {train_acc:.4f} - "
            f"ETA(rnd): {format_duration(rem_in_round)} | ETA(all): {format_duration(eta_all)}"
        )
        if self.total_seeds == 1:
            line = (
                f"[{self._now_str()}] Seed {seed} | "
                f"Round {round_num:02d}/{self.rounds_per_seed:02d} "
                f"{client_done:02d}/{self.n_clients:02d} {bar} - {format_duration(elapsed)} - "
                f"c_loss: {train_loss:.4f} - c_acc: {train_acc:.4f} - "
                f"ETA(rnd): {format_duration(rem_in_round)} | ETA(seed): {format_duration(eta_seed)}"
            )
        self._write_inline(line)

    def finish_round(
        self,
        *,
        seed: int,
        seed_idx: int,
        round_num: int,
        round_start: float,
        round_lr: float,
        test_loss: float,
        test_acc: float,
        mb_per_round: float,
    ) -> float:
        """Finalize the round bar line with test metrics, timestamps, and total ETA."""
        round_secs = time.perf_counter() - round_start
        self._completed_round_secs.append(round_secs)

        avg_r = self._avg_round_secs() or round_secs
        rem_rounds_seed = self.rounds_per_seed - round_num
        rem_rounds_all = rem_rounds_seed + (self.total_seeds - seed_idx) * self.rounds_per_seed

        eta_seed = avg_r * rem_rounds_seed
        eta_all = avg_r * rem_rounds_all
        finish_clock = (datetime.now() + timedelta(seconds=eta_all)).strftime("%H:%M:%S")

        bar = render_keras_bar(self.n_clients, self.n_clients, self.bar_width)
        if self.total_seeds > 1:
            eta_str = (
                f"ETA(seed): {format_duration(eta_seed)} | "
                f"ETA(all): {format_duration(eta_all)} (done ~{finish_clock})"
            )
        else:
            eta_str = f"ETA: {format_duration(eta_seed)} (done ~{finish_clock})"

        line = (
            f"[{self._now_str()}] Seed {seed} ({seed_idx}/{self.total_seeds}) | "
            f"Round {round_num:02d}/{self.rounds_per_seed:02d} "
            f"{self.n_clients:02d}/{self.n_clients:02d} {bar} - {format_duration(round_secs)} - "
            f"lr: {round_lr:.4f} - val_loss: {test_loss:.4f} - val_acc: {test_acc:.4f} - "
            f"mb: {mb_per_round:.1f} - {eta_str}"
        )
        self._write_final(line)
        return round_secs
